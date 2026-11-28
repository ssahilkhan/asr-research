#!/usr/bin/env python3
"""
Streaming/Live CPU-based ASR + Speaker Diarization + Doctor/Patient Labeling Pipeline
Uses:
- sherpa-onnx OnlineRecognizer (INT8 Nemotron 0.6B) for streaming ASR
- pyannote.audio for speaker diarization (offline, post-processing)
- sentence-transformers (MiniLM-L6-v2) + lightweight classifier for role labeling
- Real-time microphone input support with VAD
"""

import os
import sys
import json
import time
import argparse
import logging
import threading
import queue
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple, Callable
from collections import deque

import numpy as np
import torch
import sherpa_onnx
import librosa
import sounddevice as sd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    speaker: str = "UNKNOWN"
    role: str = "UNKNOWN"  # DOCTOR / PATIENT / UNKNOWN
    is_final: bool = False


@dataclass
class StreamingResult:
    segments: List[TranscriptSegment]
    total_duration: float
    rtf: float


class NemotronStreamingASR:
    """Wrapper for sherpa-onnx streaming ASR with INT8 Nemotron 0.6B model."""

    def __init__(
        self,
        model_dir: str,
        use_gpu: bool = False,
        sample_rate: int = 16000,
        chunk_size: float = 0.1,  # seconds per chunk (input chunk size)
        decoding_method: str = "greedy_search",
        max_active_paths: int = 4,
    ):
        self.model_dir = Path(model_dir)
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.chunk_samples = int(sample_rate * chunk_size)
        
        self.recognizer = self._create_recognizer(use_gpu, decoding_method, max_active_paths)
        self._stream = None
        self._segment_id = 0
        self._last_result = ""
        self._result_queue = queue.Queue()
        self._lock = threading.Lock()
        self._total_samples_processed = 0

    def _create_recognizer(
        self,
        use_gpu: bool,
        decoding_method: str,
        max_active_paths: int,
    ) -> sherpa_onnx.OnlineRecognizer:
        encoder = self.model_dir / "encoder.int8.onnx"
        decoder = self.model_dir / "decoder.int8.onnx"
        joiner = self.model_dir / "joiner.int8.onnx"
        tokens = self.model_dir / "tokens.txt"

        for f in [encoder, decoder, joiner, tokens]:
            if not f.exists():
                raise FileNotFoundError(f"Model file not found: {f}")

        logger.info(f"Loading Nemotron streaming model: {encoder}")

        recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            tokens=str(tokens),
            num_threads=4,
            sample_rate=self.sample_rate,
            feature_dim=80,
            decoding_method=decoding_method,
            max_active_paths=max_active_paths,
            provider="cpu" if not use_gpu else "cuda",
            hotwords_file="",
            hotwords_score=1.5,
            blank_penalty=0.0,
        )
        return recognizer

    def create_stream(self):
        """Create a new recognition stream."""
        with self._lock:
            self._stream = self.recognizer.create_stream()
            self._segment_id = 0
            self._last_result = ""
            self._total_samples_processed = 0
            # Add left padding as recommended by sherpa-onnx
            left_padding = np.zeros(int(0.3 * self.sample_rate), dtype=np.float32)
            self._stream.accept_waveform(self.sample_rate, left_padding)

    def accept_waveform(self, samples: np.ndarray) -> List[TranscriptSegment]:
        """Accept audio samples and return all new transcript segments."""
        if self._stream is None:
            self.create_stream()

        self._stream.accept_waveform(self.sample_rate, samples)
        self._total_samples_processed += len(samples)
        
        results = []
        while self.recognizer.is_ready(self._stream):
            self.recognizer.decode_stream(self._stream)
            result = self.recognizer.get_result(self._stream)
            result_text = result if isinstance(result, str) else getattr(result, 'text', str(result))
            if result_text and result_text != self._last_result:
                self._last_result = result_text
                # Calculate timestamp based on total audio processed
                current_time = self._total_samples_processed / self.sample_rate
                segment = TranscriptSegment(
                    start=max(0, current_time - self.chunk_size),
                    end=current_time,
                    text=result_text,
                    is_final=False,
                )
                results.append(segment)
                self._segment_id += 1
        
        return results

    def finalize(self) -> List[TranscriptSegment]:
        """Finalize the stream and return all final segments."""
        if self._stream is None:
            return []

        # Add tail padding
        tail_padding = np.zeros(int(0.6 * self.sample_rate), dtype=np.float32)
        self._stream.accept_waveform(self.sample_rate, tail_padding)
        self._stream.input_finished()

        final_segments = []
        while self.recognizer.is_ready(self._stream):
            self.recognizer.decode_stream(self._stream)
            result = self.recognizer.get_result(self._stream)
            result_text = result if isinstance(result, str) else getattr(result, 'text', str(result))
            if result_text and result_text != self._last_result:
                self._last_result = result_text
                current_time = self._total_samples_processed / self.sample_rate
                segment = TranscriptSegment(
                    start=max(0, current_time - self.chunk_size),
                    end=current_time,
                    text=result_text,
                    is_final=True,
                )
                final_segments.append(segment)
                self._segment_id += 1

        return final_segments

    def reset(self):
        """Reset the stream for new session."""
        with self._lock:
            self._stream = None
            self._segment_id = 0
            self._last_result = ""
            self._total_samples_processed = 0

    def get_current_transcript(self) -> str:
        """Get the current complete transcript."""
        return self._last_result


class PyannoteDiarizer:
    """Wrapper for pyannote speaker diarization (offline)."""

    def __init__(self, hf_token: Optional[str] = None, use_gpu: bool = False):
        self.hf_token = hf_token
        self.use_gpu = use_gpu
        self.pipeline = None
        self._load_pipeline()

    def _load_pipeline(self):
        try:
            from pyannote.audio import Pipeline
            logger.info("Loading pyannote diarization pipeline...")
            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=self.hf_token
            )
            if self.use_gpu and torch.cuda.is_available():
                self.pipeline.to(torch.device("cuda"))
            else:
                self.pipeline.to(torch.device("cpu"))
            logger.info("Diarization pipeline loaded")
        except Exception as e:
            logger.error(f"Failed to load pyannote: {e}")
            raise

    def diarize(self, audio_path: str) -> List[Dict]:
        """Returns list of {"speaker": str, "start": float, "end": float}"""
        import soundfile as sf
        import torch
        waveform, sample_rate = sf.read(audio_path)
        if waveform.ndim == 1:
            waveform = waveform.reshape(1, -1)
        else:
            waveform = waveform.T
        waveform = torch.from_numpy(waveform).float()
        audio_dict = {"waveform": waveform, "sample_rate": sample_rate}
        diarization = self.pipeline(audio_dict)
        segments = []
        # New pyannote 3.1 API: diarization.speaker_diarization is an Annotation
        for turn, _, speaker in diarization.speaker_diarization.itertracks(yield_label=True):
            segments.append({
                "speaker": speaker,
                "start": turn.start,
                "end": turn.end
            })
        return segments


class RoleClassifier:
    """Lightweight doctor/patient classifier using MiniLM embeddings."""

    DOCTOR_KEYWORDS = [
        "symptom", "pain", "feel", "hurt", "ache", "problem", "issue",
        "since", "when", "how long", "duration", "frequency", "severity",
        "medication", "medicine", "prescribe", "treatment", "dosage",
        "allergy", "allergic", "history", "diagnosis", "test", "scan",
        "blood", "pressure", "temperature", "fever", "cough", "cold",
        "headache", "nausea", "vomit", "dizzy", "fatigue", "tired",
        "appointment", "follow up", "referral", "specialist", "report"
    ]

    PATIENT_KEYWORDS = [
        "doctor", "sir", "madam", "please", "thank you", "yes", "no",
        "okay", "alright", "understand", "clear", "question", "doubt",
        "explain", "what", "why", "how", "when", "where", "which",
        "prescription", "medicine", "tablet", "injection", "surgery",
        "operation", "procedure", "risk", "side effect", "benefit",
        "recovery", "heal", "better", "worse", "same", "improve"
    ]

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.doctor_emb = self.model.encode(" ".join(self.DOCTOR_KEYWORDS))
        self.patient_emb = self.model.encode(" ".join(self.PATIENT_KEYWORDS))

    def classify(self, text: str) -> Tuple[str, float]:
        """Returns (role, confidence) where role is DOCTOR or PATIENT"""
        text_emb = self.model.encode(text)
        doc_sim = np.dot(text_emb, self.doctor_emb) / (np.linalg.norm(text_emb) * np.linalg.norm(self.doctor_emb))
        pat_sim = np.dot(text_emb, self.patient_emb) / (np.linalg.norm(text_emb) * np.linalg.norm(self.patient_emb))

        if doc_sim > pat_sim:
            return "DOCTOR", float(doc_sim)
        else:
            return "PATIENT", float(pat_sim)


class StreamingASRPipeline:
    """Main streaming pipeline orchestrating ASR + optional Diarization + Role Labeling."""

    def __init__(
        self,
        nemotron_model_dir: str,
        hf_token: Optional[str] = None,
        use_gpu: bool = False,
        sample_rate: int = 16000,
        chunk_duration: float = 0.1,
        enable_diarization: bool = True,
        enable_role_classification: bool = True,
        on_segment: Optional[Callable[[TranscriptSegment], None]] = None,
    ):
        self.asr = NemotronStreamingASR(
            model_dir=nemotron_model_dir,
            use_gpu=use_gpu,
            sample_rate=sample_rate,
            chunk_size=chunk_duration,
        )
        self.diarizer = PyannoteDiarizer(hf_token, use_gpu) if enable_diarization else None
        self.role_classifier = RoleClassifier() if enable_role_classification else None
        self.on_segment = on_segment
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.chunk_samples = int(sample_rate * chunk_duration)
        
        self._audio_queue = queue.Queue()
        self._running = False
        self._processing_thread = None
        self._segments_buffer = []
        self._full_audio_buffer = []

    def start(self):
        """Start the streaming pipeline."""
        self._running = True
        self.asr.create_stream()
        self._segments_buffer = []
        self._full_audio_buffer = []
        self._processing_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._processing_thread.start()
        logger.info("Streaming pipeline started")

    def stop(self) -> StreamingResult:
        """Stop the pipeline and return final results."""
        self._running = False
        if self._processing_thread:
            self._processing_thread.join(timeout=5.0)
        
        # Save full audio for diarization first
        if self._full_audio_buffer:
            full_audio = np.concatenate(self._full_audio_buffer)
            temp_path = "temp_streaming_audio.wav"
            import soundfile as sf
            sf.write(temp_path, full_audio, self.sample_rate)
            
            # Run diarization if enabled
            if self.diarizer:
                logger.info("Running speaker diarization...")
                diar_segments = self.diarizer.diarize(temp_path)
                self._align_and_classify(diar_segments)
            
            # Cleanup
            try:
                os.remove(temp_path)
            except:
                pass
        
        # Finalize ASR (after diarization so final segments get speaker labels)
        final_segments = self.asr.finalize()
        self._segments_buffer.extend(final_segments)
        
        # Re-align and classify final segments
        if self.diarizer and self._full_audio_buffer:
            self._align_and_classify(diar_segments)

        total_duration = len(self._full_audio_buffer) * self.chunk_duration if self._full_audio_buffer else 0
        return StreamingResult(
            segments=self._segments_buffer,
            total_duration=total_duration,
            rtf=0.0,  # Will be calculated based on actual processing time
        )

    def add_audio(self, samples: np.ndarray):
        """Add audio samples to the processing queue."""
        if self._running:
            self._audio_queue.put(samples.copy())
            self._full_audio_buffer.append(samples.copy())

    def _process_loop(self):
        """Main processing loop for streaming ASR."""
        buffer = np.array([], dtype=np.float32)
        
        while self._running or not self._audio_queue.empty():
            try:
                chunk = self._audio_queue.get(timeout=0.1)
                buffer = np.concatenate([buffer, chunk])
                
                # Process in chunk-sized pieces
                while len(buffer) >= self.chunk_samples:
                    process_chunk = buffer[:self.chunk_samples]
                    buffer = buffer[self.chunk_samples:]
                    
                    segments = self.asr.accept_waveform(process_chunk)
                    for segment in segments:
                        # Classify role if enabled (only for final segments or longer text)
                        if self.role_classifier and (segment.is_final or len(segment.text) > 20):
                            role, confidence = self.role_classifier.classify(segment.text)
                            segment.role = role
                        
                        self._segments_buffer.append(segment)
                        
                        if self.on_segment:
                            self.on_segment(segment)
                        
                        logger.info(f"[LIVE] {segment.text} ({segment.role})")
                        
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Processing error: {e}")

    def _align_and_classify(self, diar_segments: List[Dict]):
        """Align ASR segments with diarization and classify roles."""
        for seg in self._segments_buffer:
            # Find matching diarization segment
            matched = False
            for dseg in diar_segments:
                if dseg["start"] <= seg.start < dseg["end"]:
                    seg.speaker = dseg["speaker"]
                    matched = True
                    break
            
            # If no exact match, find closest diarization segment (by distance to segment boundaries)
            if not matched and diar_segments:
                # Find segment with minimum distance to either start or end
                def dist_to_seg(d):
                    return min(abs(d["start"] - seg.start), abs(d["end"] - seg.start))
                closest = min(diar_segments, key=dist_to_seg)
                if dist_to_seg(closest) < 1.0:  # Within 1 second
                    seg.speaker = closest["speaker"]
            
            # Classify role for each segment
            if self.role_classifier and seg.role == "UNKNOWN":
                role, confidence = self.role_classifier.classify(seg.text)
                seg.role = role

    def get_segments(self) -> List[TranscriptSegment]:
        """Get current transcript segments."""
        return self._segments_buffer.copy()


class MicrophoneStream:
    """Real-time microphone input stream."""

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_duration: float = 0.1,
        device: Optional[int] = None,
    ):
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.chunk_samples = int(sample_rate * chunk_duration)
        self.device = device
        self._stream = None
        self._callback = None

    def start(self, callback: Callable[[np.ndarray], None]):
        """Start microphone capture with callback for each chunk."""
        self._callback = callback
        
        def audio_callback(indata, frames, time_info, status):
            if status:
                logger.warning(f"Audio status: {status}")
            if self._callback:
                self._callback(indata[:, 0].copy())

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype='float32',
            blocksize=self.chunk_samples,
            device=self.device,
            callback=audio_callback,
        )
        self._stream.start()
        logger.info(f"Microphone started (device={self.device}, sr={self.sample_rate})")

    def stop(self):
        """Stop microphone capture."""
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        logger.info("Microphone stopped")

    @staticmethod
    def list_devices():
        """List available audio input devices."""
        devices = sd.query_devices()
        input_devices = [(i, d['name']) for i, d in enumerate(devices) if d['max_input_channels'] > 0]
        for idx, name in input_devices:
            print(f"  [{idx}] {name}")
        return input_devices


def save_results(result: StreamingResult, output_path: str):
    """Save streaming results to JSON and Markdown."""
    # JSON
    output_data = {
        "total_duration": result.total_duration,
        "rtf": result.rtf,
        "segments": [asdict(s) for s in result.segments]
    }
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)
    logger.info(f"Results saved to {output_path}")

    # Markdown report
    report_path = output_path.replace(".json", "_report.md")
    with open(report_path, "w") as f:
        f.write(f"# Streaming ASR + Diarization + Role Labeling Report\n\n")
        f.write(f"**Total Duration:** {result.total_duration:.2f}s\n")
        f.write(f"**Real-Time Factor (RTF):** {result.rtf:.3f}\n\n")
        f.write(f"## Segments\n\n")
        f.write(f"| # | Start | End | Speaker | Role | Final | Text |\n")
        f.write(f"|---|-------|-----|---------|------|-------|------|\n")
        for i, seg in enumerate(result.segments):
            text = seg.text.replace("|", "\\|")[:100]
            f.write(f"| {i} | {seg.start:.2f} | {seg.end:.2f} | {seg.speaker} | {seg.role} | {seg.is_final} | {text} |\n")
    logger.info(f"Report saved to {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Streaming ASR + Diarization + Role Labeling")
    parser.add_argument("--nemotron-model", default=r"D:\asr_research\sherpa-onnx-nemotron-streaming-en-0.6b-int8",
                        help="Path to Nemotron streaming model directory")
    parser.add_argument("--hf-token", help="HuggingFace token for pyannote models")
    parser.add_argument("--use-gpu", action="store_true", help="Use GPU if available")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Sample rate")
    parser.add_argument("--chunk-duration", type=float, default=0.1, help="Chunk duration in seconds")
    parser.add_argument("--no-diarization", action="store_true", help="Disable speaker diarization")
    parser.add_argument("--no-role-classification", action="store_true", help="Disable role classification")
    parser.add_argument("--output", "-o", help="Output JSON file path")
    parser.add_argument("--list-devices", action="store_true", help="List audio input devices and exit")
    parser.add_argument("--device", type=int, help="Audio input device index")
    parser.add_argument("--file", help="Process audio file instead of live microphone")
    
    args = parser.parse_args()

    if args.list_devices:
        MicrophoneStream.list_devices()
        return

    if not os.path.exists(args.nemotron_model):
        logger.error(f"Nemotron model not found: {args.nemotron_model}")
        sys.exit(1)

    def on_segment(segment: TranscriptSegment):
        print(f"\r[LIVE] {segment.start:.1f}s: {segment.text} ({segment.role})", end="", flush=True)

    pipeline = StreamingASRPipeline(
        nemotron_model_dir=args.nemotron_model,
        hf_token=args.hf_token,
        use_gpu=args.use_gpu,
        sample_rate=args.sample_rate,
        chunk_duration=args.chunk_duration,
        enable_diarization=not args.no_diarization,
        enable_role_classification=not args.no_role_classification,
        on_segment=on_segment,
    )

    if args.file:
        # Process file in streaming simulation mode
        logger.info(f"Processing file: {args.file}")
        audio, sr = librosa.load(args.file, sr=args.sample_rate, mono=True)
        num_chunks = (len(audio) + pipeline.chunk_samples - 1) // pipeline.chunk_samples
        logger.info(f"Audio duration: {len(audio)/sr:.2f}s, Chunks to process: {num_chunks}")
        
        pipeline.start()
        # Simulate streaming by feeding chunks (no artificial delay for file processing)
        for i in range(0, len(audio), pipeline.chunk_samples):
            chunk = audio[i:i + pipeline.chunk_samples]
            if len(chunk) < pipeline.chunk_samples:
                chunk = np.pad(chunk, (0, pipeline.chunk_samples - len(chunk)))
            pipeline.add_audio(chunk)
        
        # Wait for all chunks to be processed
        logger.info("Waiting for processing to complete...")
        while not pipeline._audio_queue.empty():
            time.sleep(0.1)
        time.sleep(0.5)  # Extra time for finalization
        result = pipeline.stop()
        
    else:
        # Live microphone mode
        mic = MicrophoneStream(
            sample_rate=args.sample_rate,
            chunk_duration=args.chunk_duration,
            device=args.device,
        )
        
        print("\n=== LIVE STREAMING ASR ===")
        print("Speak into microphone. Press Ctrl+C to stop.\n")
        
        pipeline.start()
        mic.start(lambda chunk: pipeline.add_audio(chunk))
        
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n\nStopping...")
        finally:
            mic.stop()
            result = pipeline.stop()

    print(f"\n\n=== FINAL RESULTS ===")
    print(f"Duration: {result.total_duration:.2f}s")
    print(f"Segments: {len(result.segments)}")
    for i, seg in enumerate(result.segments):
        print(f"  [{i}] {seg.start:.2f}-{seg.end:.2f} | {seg.speaker} | {seg.role} | {seg.text}")

    if args.output:
        save_results(result, args.output)


if __name__ == "__main__":
    main()