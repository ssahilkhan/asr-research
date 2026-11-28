# ASR Medical Pipelines

Offline and streaming ASR pipelines for doctor-patient conversations with speaker diarization and role classification.

## Features

- **Offline Pipeline** (`asr_diarization_pipeline.py`): sherpa-onnx MedASR CTC EN (INT8) — ~18x real-time on CPU
- **Streaming Pipeline** (`streaming_asr_pipeline.py`): NVIDIA Nemotron 0.6B INT8 — ~1s latency, high accuracy
- **Speaker Diarization**: pyannote.audio 3.1 (requires HF token)
- **Role Classification**: MiniLM-L6-v2 + keyword similarity (DOCTOR/PATIENT)
- **Real-time Microphone**: Live transcription with `sounddevice`
- **File Processing**: Streaming simulation mode
- **Outputs**: JSON + Markdown reports

## Quick Start

```bash
# Clone and setup
git clone https://github.com/ssahilkhan/asr-research
cd asr-research
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Download models (see Models section below)
```

## Usage

### Streaming (Live Microphone)
```bash
python pipeline/streaming_asr_pipeline.py --output live.json
# Press Ctrl+C to stop
```

### Streaming (Audio File)
```bash
python pipeline/streaming_asr_pipeline.py --file audio.wav --output results.json --hf-token YOUR_HF_TOKEN
```

### Offline (Full Audio File)
```bash
python pipeline/asr_diarization_pipeline.py audio.wav --hf-token YOUR_HF_TOKEN --output results.json
```

### List Audio Devices
```bash
python pipeline/streaming_asr_pipeline.py --list-devices
```

## Models

### Offline Pipeline
- **ASR**: [sherpa-onnx MedASR CTC EN INT8](https://huggingface.co/csukuangfj/sherpa-onnx-medasr-ctc-en-int8-2025-12-25) (147 MB)
- **Diarization**: pyannote/speaker-diarization-3.1 (auto-downloaded with HF token)
- **Role Classification**: sentence-transformers/all-MiniLM-L6-v2 (auto-downloaded)

### Streaming Pipeline
- **ASR**: [NVIDIA Nemotron 0.6B INT8](https://huggingface.co/csukuangfj/sherpa-onnx-nemotron-speech-streaming-en-0.6b-int8-2026-01-14) (663 MB)

Download models manually and place in:
```
D:\asr_research\sherpa-onnx-medasr-ctc-en-int8-2025-12-25\        # Offline
D:\asr_research\sherpa-onnx-nemotron-streaming-en-0.6b-int8\      # Streaming
```

Or use Hugging Face Hub auto-download (set `HF_TOKEN` env var).

## Requirements

```
sherpa-onnx
pyannote.audio
sentence-transformers
librosa
sounddevice
soundfile
torch
numpy
```

## HF Token Setup

Required for pyannote diarization models:

1. Get token: https://huggingface.co/settings/tokens
2. Accept licenses:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
   - https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM
3. Use: `--hf-token YOUR_TOKEN` or set `HF_TOKEN` env var

## Output Format

**JSON** (`results.json`):
```json
{
  "total_duration": 10.5,
  "rtf": 0.05,
  "segments": [
    {"start": 0.0, "end": 2.5, "text": "Hello doctor", "speaker": "SPEAKER_00", "role": "PATIENT", "is_final": true}
  ]
}
```

**Markdown** (`results_report.md`): Human-readable table with timestamps, speakers, roles, and transcripts.

## Architecture

```
Audio Input
    │
    ▼
┌─────────────────────┐
│  Streaming ASR      │  sherpa-onnx OnlineRecognizer (Nemotron 0.6B)
│  (OnlineRecognizer) │
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  Speaker Diarization│  pyannote.audio 3.1 (offline, post-processing)
│  (pyannote)         │
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  Role Classification│  MiniLM-L6-v2 + keyword similarity
│  (DOCTOR/PATIENT)   │
└─────────┬───────────┘
          ▼
    JSON + Markdown
```

## Benchmarks

| Model | Type | RTF | Speed | Size |
|-------|------|-----|-------|------|
| MedASR CTC EN | Offline | 0.055 | 18x | 147 MB |
| Nemotron 0.6B | Streaming | ~0.1 | ~10x | 663 MB |

## License

Apache-2.0 (models retain their original licenses)