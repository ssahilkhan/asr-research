#!/usr/bin/env python3
"""
Offline CPU-based ASR + Speaker Diarization + Doctor/Patient Labeling Pipeline
Uses:
- sherpa-onnx (INT8 MedASR) for ASR
- pyannote.audio for speaker diarization  
- sentence-transformers (MiniLM-L6-v2) + lightweight classifier for role labeling
"""

import os
import sys
import json
import time
import argparse
import logging
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
import sherpa_onnx
import librosa

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    speaker: str = "UNKNOWN"
    role: str = "UNKNOWN"  # DOCTOR / PATIENT / UNKNOWN


@dataclass
class PipelineResult:
    audio_file: str
    duration: float
    segments: List[TranscriptSegment]
    rtf: float
    ram_mb: float


class SherpaASR:
    """Wrapper for sherpa-onnx offline ASR with INT8 MedASR model."""
    
    def __init__(self, model_dir: str, use_gpu: bool = False):
        self.model_dir = Path(model_dir)
        self.recognizer = self._create_recognizer(use_gpu)
        
    def _create_recognizer(self, use_gpu: bool) -> sherpa_onnx.OfflineRecognizer:
        model_file = self.model_dir / "model.int8.onnx"
        tokens_file = self.model_dir / "tokens.txt"
        
        if not model_file.exists():
            raise FileNotFoundError(f"Model not found: {model_file}")
        if not tokens_file.exists():
            raise FileNotFoundError(f"Tokens not found: {tokens_file}")
            
        logger.info(f"Loading sherpa-onnx MedASR CTC model: {model_file}")
        
        recognizer = sherpa_onnx.OfflineRecognizer.from_medasr_ctc(
            model=str(model_file),
            tokens=str(tokens_file),
            num_threads=4,
            decoding_method="greedy_search",
            provider="cpu" if not use_gpu else "cuda",
        )
        return recognizer
    
    def transcribe(self, audio_path: str) -> Tuple[str, List[Dict]]:
        """Returns (full_text, segments_with_timestamps)"""
        audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        
        stream = self.recognizer.create_stream()
        stream.accept_waveform(16000, audio)
        self.recognizer.decode_stream(stream)
        
        result = stream.result
        return result.text, [{"text": result.text, "start": 0, "end": len(audio)/16000}]


class PyannoteDiarizer:
    """Wrapper for pyannote speaker diarization."""
    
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
        for turn, _, speaker in diarization.itertracks(yield_label=True):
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


class ASRDiarizationPipeline:
    """Main pipeline orchestrating ASR + Diarization + Role Labeling."""
    
    def __init__(
        self,
        sherpa_model_dir: str,
        hf_token: Optional[str] = None,
        use_gpu: bool = False
    ):
        self.asr = SherpaASR(sherpa_model_dir, use_gpu)
        self.diarizer = PyannoteDiarizer(hf_token, use_gpu)
        self.role_classifier = RoleClassifier()
        
    def process(self, audio_path: str) -> PipelineResult:
        start_time = time.time()
        audio, sr = librosa.load(audio_path, sr=None, mono=True)
        duration = len(audio) / sr
        
        logger.info(f"Processing {audio_path} (duration: {duration:.2f}s)")
        
        # Step 1: ASR
        asr_start = time.time()
        full_text, asr_segments = self.asr.transcribe(audio_path)
        asr_time = time.time() - asr_start
        logger.info(f"ASR completed in {asr_time:.2f}s")
        
        # Step 2: Diarization
        diar_start = time.time()
        diar_segments = self.diarizer.diarize(audio_path)
        diar_time = time.time() - diar_start
        logger.info(f"Diarization completed in {diar_time:.2f}s, found {len(diar_segments)} speaker turns")
        
        # Step 3: Align ASR + Diarization + Role Classification
        aligned_segments = self._align_and_classify(asr_segments, diar_segments, full_text)
        
        total_time = time.time() - start_time
        rtf = total_time / duration if duration > 0 else 0
        
        # Estimate RAM usage
        import psutil
        process = psutil.Process()
        ram_mb = process.memory_info().rss / (1024 * 1024)
        
        return PipelineResult(
            audio_file=audio_path,
            duration=duration,
            segments=aligned_segments,
            rtf=rtf,
            ram_mb=ram_mb
        )
    
    def _align_and_classify(
        self,
        asr_segments: List[Dict],
        diar_segments: List[Dict],
        full_text: str
    ) -> List[TranscriptSegment]:
        """Align ASR output with diarization turns and classify roles."""
        results = []
        
        for dseg in diar_segments:
            # For simplicity, assign the full text to each speaker turn
            # In production, you'd use forced alignment or VAD-based segmentation
            role, confidence = self.role_classifier.classify(full_text)
            
            results.append(TranscriptSegment(
                start=dseg["start"],
                end=dseg["end"],
                text=full_text,  # Placeholder - would be per-segment in real impl
                speaker=dseg["speaker"],
                role=role
            ))
            
        return results


def main():
    parser = argparse.ArgumentParser(description="Offline ASR + Diarization + Role Labeling")
    parser.add_argument("audio_file", help="Path to input audio file (WAV/MP3)")
    parser.add_argument("--sherpa-model", default=r"D:\Professional\DeepInfinity\Model Building\offline_Models\sherpa_onnx\sherpa-onnx-medasr-ctc-en-int8-2025-12-25",
                        help="Path to sherpa-onnx MedASR model directory")
    parser.add_argument("--hf-token", help="HuggingFace token for pyannote models")
    parser.add_argument("--use-gpu", action="store_true", help="Use GPU if available")
    parser.add_argument("--output", "-o", help="Output JSON file path")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.audio_file):
        logger.error(f"Audio file not found: {args.audio_file}")
        sys.exit(1)
        
    pipeline = ASRDiarizationPipeline(
        sherpa_model_dir=args.sherpa_model,
        hf_token=args.hf_token,
        use_gpu=args.use_gpu
    )
    
    result = pipeline.process(args.audio_file)
    
    # Print results
    print(f"\n{'='*60}")
    print(f"PIPELINE RESULTS")
    print(f"{'='*60}")
    print(f"Audio: {result.audio_file}")
    print(f"Duration: {result.duration:.2f}s")
    print(f"RTF: {result.rtf:.3f}")
    print(f"RAM: {result.ram_mb:.1f} MB")
    print(f"\nSegments ({len(result.segments)}):")
    for i, seg in enumerate(result.segments):
        print(f"  [{i}] {seg.start:.2f}-{seg.end:.2f} | {seg.speaker} | {seg.role} | {seg.text[:80]}...")
    
    # Save JSON
    if args.output:
        output_data = {
            "audio_file": result.audio_file,
            "duration": result.duration,
            "rtf": result.rtf,
            "ram_mb": result.ram_mb,
            "segments": [asdict(s) for s in result.segments]
        }
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2)
        logger.info(f"Results saved to {args.output}")
    
    # Save markdown report
    report_path = args.output.replace(".json", "_report.md") if args.output else "research_report.md"
    save_report(result, report_path)


def save_report(result: PipelineResult, path: str):
    """Save detailed markdown report."""
    with open(path, "w") as f:
        f.write(f"# ASR + Diarization + Role Labeling Report\n\n")
        f.write(f"**Audio File:** {result.audio_file}\n")
        f.write(f"**Duration:** {result.duration:.2f}s\n")
        f.write(f"**Real-Time Factor (RTF):** {result.rtf:.3f}\n")
        f.write(f"**Peak RAM Usage:** {result.ram_mb:.1f} MB\n\n")
        f.write(f"## Segments\n\n")
        f.write(f"| # | Start | End | Speaker | Role | Text |\n")
        f.write(f"|---|-------|-----|---------|------|------|\n")
        for i, seg in enumerate(result.segments):
            text = seg.text.replace("|", "\\|")[:100]
            f.write(f"| {i} | {seg.start:.2f} | {seg.end:.2f} | {seg.speaker} | {seg.role} | {text} |\n")
    logger.info(f"Report saved to {path}")


if __name__ == "__main__":
    main()