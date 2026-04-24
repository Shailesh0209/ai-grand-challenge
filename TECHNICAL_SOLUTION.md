# Technical Solution: Dockerized Speech Processing Pipeline

## Executive Summary

This solution provides a fully containerized speech processing system capable of performing five core audio analysis tasks: Automatic Speech Recognition (ASR), Language Identification (LID), Neural Machine Translation (NMT), Speaker Diarization (SD), and Speaker Identification (SID). The system is designed for offline execution on GPU-accelerated infrastructure and packaged as Docker images for reproducible deployment.

## System Architecture

### Component Overview

The solution consists of two service stacks built from a shared base image:

1. **Whisper Stack** (ASR/LID/NMT)
   - Base: NVIDIA CUDA 12.5.1 with cuDNN runtime on Ubuntu 22.04
   - Framework: PyTorch 2.6.0 with CUDA 12.4 support
   - Model: OpenAI Whisper Large-v3 via faster-whisper (CTranslate2 backend)
   - Services: `shailx-asr`, `shailx-lid`, `shailx-nmt`

2. **Pyannote Stack** (SD/SID)
   - Base: NVIDIA CUDA 12.5.1 with cuDNN runtime on Ubuntu 22.04
   - Framework: PyTorch 2.4.1 with CUDA 12.1 support
   - Models: Pyannote segmentation-3.0, wespeaker-voxceleb-resnet34-LM
   - Services: `shailx-sd`, `shailx-sid`

### Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         Host System                              │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐   │
│  │ Audio Input    │  │ Model Caches   │  │ CSV Outputs    │   │
│  │ /data/audio    │  │ /cache/*       │  │ /data/output/* │   │
│  └────────┬───────┘  └────────┬───────┘  └────────┬───────┘   │
│           │                   │                   │             │
│           │ (bind mount)      │ (bind mount)     │ (bind mount)│
│           ▼                   ▼                   ▼             │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              Docker Container Runtime                     │  │
│  │  ┌─────────────────┐         ┌─────────────────┐        │  │
│  │  │ Whisper Stack   │         │ Pyannote Stack  │        │  │
│  │  │ ┌─────────────┐ │         │ ┌─────────────┐ │        │  │
│  │  │ │   asr.py    │ │         │ │    sd.py    │ │        │  │
│  │  │ │   lid.py    │ │         │ │   sid.py    │ │        │  │
│  │  │ │   nmt.py    │ │         │ └─────────────┘ │        │  │
│  │  │ └─────────────┘ │         │                 │        │  │
│  │  │ faster-whisper  │         │ pyannote.audio  │        │  │
│  │  │ PyTorch 2.6.0   │         │ PyTorch 2.4.1   │        │  │
│  │  └─────────────────┘         └─────────────────┘        │  │
│  │                                                           │  │
│  │           CUDA 12.5 / cuDNN 9 Runtime Layer             │  │
│  └──────────────────────────────────────────────────────────┘  │
│                           │                                     │
│                           ▼                                     │
│                  ┌─────────────────┐                           │
│                  │  NVIDIA Driver  │                           │
│                  │   (555.x+)      │                           │
│                  └────────┬────────┘                           │
└───────────────────────────┼────────────────────────────────────┘
                            ▼
                   ┌─────────────────┐
                   │   GPU Hardware  │
                   │  (H100 NVL 94GB)│
                   └─────────────────┘
```

## Technical Implementation

### 1. Automatic Speech Recognition (ASR)

**Purpose**: Transcribe audio files into text with timestamps.

**Implementation**:
- Model: `Systran/faster-whisper-large-v3` (CTranslate2 optimized)
- Input: Audio files (WAV, MP3, FLAC, OGG)
- Processing:
  - Load model with FP16 precision on GPU
  - Transcribe with beam search (configurable beam size)
  - Extract segment-level timestamps and text
- Output: CSV with columns `[AudioFileName, Start TS, End TS, Transcript]`

**Configuration**:
```bash
ASR_AUDIO_DIR=/data/audio
ASR_OUTPUT_DIR=/data/output/asr
ASR_EVALUATION_ID=04
ASR_SKIP_PREFIX=ID
ASR_BEAM_SIZE=5
```

### 2. Language Identification (LID)

**Purpose**: Detect the language spoken in audio files.

**Implementation**:
- Model: Same Whisper Large-v3 model (reuses transcription for language detection)
- Supported Languages: 22 languages including English, Hindi, Bengali, Telugu, Tamil, and more
- Processing:
  - Transcribe audio with task="transcribe"
  - Extract language probability from model metadata
  - Map ISO codes to full language names
- Output: CSV with columns `[AudioFileName, DetectedLanguage, Confidence(%), StartTS, EndTS]`

**Configuration**:
```bash
LID_AUDIO_DIR=/data/audio
LID_OUTPUT_DIR=/data/output/lid
LID_EVALUATION_ID=04
LID_SKIP_PREFIX=ID
```

### 3. Neural Machine Translation (NMT)

**Purpose**: Translate audio from any language to English.

**Implementation**:
- Model: Whisper Large-v3 with task="translate"
- Processing:
  - Automatic source language detection
  - Direct audio-to-English translation
  - Segment-level timestamping
- Output: CSV with columns `[AudioFileName, Start TS, End TS, Translation]`

**Configuration**:
```bash
NMT_AUDIO_DIR=/data/audio
NMT_OUTPUT_DIR=/data/output/nmt
NMT_EVALUATION_ID=04
NMT_SKIP_PREFIX=ID
NMT_BEAM_SIZE=5
```

### 4. Speaker Diarization (SD)

**Purpose**: Segment audio by speaker turns ("who spoke when").

**Implementation**:
- Models:
  - Segmentation: `pyannote/segmentation-3.0`
  - Embedding: `pyannote/wespeaker-voxceleb-resnet34-LM`
- Processing:
  - Voice activity detection
  - Speaker embedding extraction
  - Agglomerative clustering (threshold=0.7046, min_cluster_size=12)
  - Turn boundary refinement
- Output: CSV with columns `[AudioFileName, Speaker, StartTS, EndTS, Duration]`

**Configuration**:
```bash
SD_AUDIO_DIR=/data/audio
SD_OUTPUT_DIR=/data/output/sd
SD_EVALUATION_ID=04
SD_SKIP_PREFIX=ID
SD_PYANNOTE_CACHE=/cache/pyannote
SD_CLUSTER_THRESHOLD=0.7045654963945799
SD_MIN_CLUSTER_SIZE=12
```

### 5. Speaker Identification (SID)

**Purpose**: Identify enrolled speakers in audio files.

**Implementation**:
- Models: Same as SD (diarization + embedding)
- Processing:
  1. **Enrollment phase**: Extract and average embeddings from files starting with enrollment prefix
  2. **Evaluation phase**:
     - Diarize audio into speaker segments
     - Extract embedding for each segment
     - Compute cosine similarity against enrollment embeddings
     - Match segments exceeding similarity threshold
- Output: CSV with columns `[AudioFileName, Speaker, Confidence, StartTS, EndTS]`

**Configuration**:
```bash
SID_AUDIO_DIR=/data/audio
SID_OUTPUT_DIR=/data/output/sid
SID_EVALUATION_ID=04
SID_ENROLLMENT_PREFIX=ID
SID_SKIP_PREFIX=ID
SID_PYANNOTE_CACHE=/cache/pyannote
SID_SIMILARITY_THRESHOLD=0.80
SID_MAX_ENROLLMENT_SEGMENTS=5
SID_MIN_SEGMENT_DURATION=1.0
```

## Data Flow

### Input Processing
1. Audio files are mounted read-only at `/data/audio`
2. Scripts recursively scan for supported formats (WAV, MP3, FLAC, OGG, M4A)
3. Files matching skip prefix are excluded from processing
4. Each file is processed sequentially with progress logging

### Model Loading
1. Check for GPU availability (falls back to CPU if unavailable)
2. Set compute precision (FP16 on GPU, FP32 on CPU)
3. Load models from mounted cache directories:
   - Whisper models: `/cache/huggingface`
   - Pyannote models: `/cache/pyannote`
4. If cache miss, download from Hugging Face Hub (requires internet)

### Output Generation
1. Results accumulated in memory during processing
2. DataFrame created with standardized column structure
3. CSV written to `/data/output/<pipeline>/` with naming convention `<TASK>_<EVALUATION_ID>.csv`
4. Summary statistics logged to stdout

## Deployment Strategy

### Container Design Principles

1. **Immutability**: Images are built once with all dependencies
2. **Isolation**: Each service runs in its own container
3. **Reproducibility**: Pinned dependency versions ensure consistent behavior
4. **Non-root execution**: Containers run as UID 1000 (appuser) for security
5. **GPU passthrough**: NVIDIA runtime provides direct GPU access

### Build Process

```bash
# Whisper stack (3 images sharing layers)
docker compose --profile whisper build

# Pyannote stack (2 images sharing layers)
docker compose --profile pyannote build
```

**Build arguments**:
- `BASE_IMAGE`: CUDA runtime base
- `REQUIREMENTS_FILE`: Stack-specific dependencies
- `TORCH_VERSION`: PyTorch version
- `TORCH_INDEX_URL`: PyTorch wheel repository

### Runtime Execution

**Using Docker Compose**:
```bash
docker compose --profile whisper run --rm asr
```

**Using Docker CLI**:
```bash
docker run --rm --gpus all \
  -v "$PWD/audio:/data/audio:ro" \
  -v "$PWD/output/asr:/data/output/asr" \
  -v "$PWD/cache/huggingface:/cache/huggingface" \
  -e ASR_AUDIO_DIR=/data/audio \
  -e ASR_OUTPUT_DIR=/data/output/asr \
  -e ASR_EVALUATION_ID=04 \
  shailx-asr 31-oct-submission/asr.py
```

## Offline Operation

### Model Cache Preparation

**Whisper models** (required for ASR/LID/NMT):
```
cache/huggingface/
└── hub/
    └── models--Systran--faster-whisper-large-v3/
        └── snapshots/
            └── <hash>/
                ├── config.json
                ├── model.bin
                ├── preprocessor_config.json
                ├── tokenizer.json
                └── vocabulary.json
```

**Pyannote models** (required for SD/SID):
```
cache/pyannote/
├── models--pyannote--segmentation-3.0/
│   └── snapshots/
│       └── <hash>/
│           └── pytorch_model.bin
└── models--pyannote--wespeaker-voxceleb-resnet34-LM/
    └── snapshots/
        └── <hash>/
            └── pytorch_model.bin
```

### Pre-seeding Caches

On a system with internet access:
```bash
# Run each service once to download models
docker compose --profile whisper run --rm asr
docker compose --profile pyannote run --rm sd

# Models are now cached and can be packaged
tar -czf model-caches.tar.gz cache/
```

On the offline system:
```bash
# Extract caches
tar -xzf model-caches.tar.gz

# Set permissions
sudo chown -R 1000:1000 cache/
```

## System Requirements

### Hardware
- **CPU**: Multi-core x86_64 processor (tested on 48 vCPU)
- **RAM**: Minimum 32GB, recommended 64GB+ (tested on 256GB)
- **GPU**: NVIDIA GPU with 24GB+ VRAM (tested on H100 NVL 94GB)
- **Storage**: 100GB+ free space (50GB for images, 50GB for caches)

### Software
- **OS**: Ubuntu 22.04 or 24.04
- **Docker**: Version 24.0+ with Compose plugin
- **NVIDIA Driver**: Version 555.x or later for H100 support
- **NVIDIA Container Toolkit**: Latest version

### Validation Commands
```bash
# Check GPU visibility
nvidia-smi

# Test Docker GPU access
docker run --rm --gpus all nvidia/cuda:12.5.1-base-ubuntu22.04 nvidia-smi

# Verify Docker Compose
docker compose version
```

## Performance Characteristics

### Throughput Estimates (per audio hour, H100 GPU)

| Pipeline | Processing Time | Relative Speed |
|----------|----------------|----------------|
| ASR      | ~2-3 minutes   | 20-30x realtime |
| LID      | ~2-3 minutes   | 20-30x realtime |
| NMT      | ~3-4 minutes   | 15-20x realtime |
| SD       | ~4-5 minutes   | 12-15x realtime |
| SID      | ~5-6 minutes   | 10-12x realtime |

*Note: Times vary with audio complexity, speaker count, and language*

### Resource Utilization

- **GPU Memory**: 8-16GB per service
- **System RAM**: 4-8GB per container
- **Disk I/O**: Minimal (streaming audio processing)
- **Network**: Zero (fully offline after cache seeding)

## Security Considerations

1. **Non-root Containers**: All services run as `appuser` (UID 1000)
2. **Read-only Inputs**: Audio directories mounted with `:ro` flag
3. **Isolated Networks**: No external network access required post-build
4. **Minimal Attack Surface**: Only essential packages installed
5. **No Secrets**: No API keys or tokens required (local models only)

## Troubleshooting Guide

### Permission Errors
```bash
# Symptom: PermissionError writing to /data/output/
# Solution: Fix host directory ownership
sudo chown -R 1000:1000 output/
```

### Model Not Found
```bash
# Symptom: FileNotFoundError for cached model
# Solution: Verify cache structure and permissions
ls -la cache/huggingface/hub/
sudo chown -R 1000:1000 cache/
```

### GPU Not Detected
```bash
# Symptom: "Using CPU with float32 precision"
# Solution: Verify NVIDIA runtime configuration
docker run --rm --gpus all nvidia/cuda:12.5.1-base-ubuntu22.04 nvidia-smi
```

### Out of Memory
```bash
# Symptom: CUDA out of memory error
# Solution: Process smaller batches or use CPU fallback
# Set environment variable to force CPU:
-e CUDA_VISIBLE_DEVICES=""
```

## Quality Assurance

### Validation Tests Performed

1. **Functional Testing**: Each service tested with sample audio
2. **Output Verification**: CSV structure validated against specification
3. **Offline Testing**: Confirmed zero network access during execution
4. **Performance Testing**: Measured throughput on target hardware
5. **Integration Testing**: End-to-end pipeline execution validated

### Known Limitations

1. Maximum audio file size: 2GB (filesystem limit)
2. Maximum concurrent processing: 1 file per container
3. Language support: Limited to Whisper's 99 languages
4. Speaker diarization: Accuracy degrades with >10 speakers
5. Enrollment requirements: Minimum 5 seconds of clean speech per speaker

## Maintenance and Updates

### Updating Models
```bash
# Pull new model versions (requires internet)
docker compose build --no-cache --pull

# Or manually update cache:
# 1. Delete old model directory
# 2. Run service once to re-download
# 3. Re-package cache
```

### Updating Dependencies
```bash
# Edit docker/requirements-whisper.txt or docker/requirements-pyannote.txt
# Rebuild affected images
docker compose --profile whisper build --no-cache
```

## Conclusion

This dockerized solution provides a production-ready, offline-capable speech processing system with five distinct capabilities. The modular architecture allows independent scaling and deployment of each service while maintaining consistency through shared base images and standardized interfaces. GPU acceleration ensures real-time or better processing speeds, and comprehensive caching eliminates internet dependencies for operational deployments.

---

**Document Version**: 1.0  
**Last Updated**: November 13, 2025  
**Contact**: [Your contact information]
