# End-to-End Project Documentation

Document date: 2026-04-24

## 1. Executive Summary

This repository contains an offline-oriented speech processing solution for the AI Grand Challenge / Vaani AI style evaluation workflow. The project processes batches of audio files and produces task-specific CSV outputs for five core speech intelligence components:

1. Automatic Speech Recognition (ASR): Converts speech audio into timestamped text.
2. Language Identification (LID): Detects the spoken language and confidence.
3. Neural Machine Translation (NMT): Translates source speech into English text.
4. Speaker Diarization (SD): Segments audio into speaker turns.
5. Speaker Identification (SID): Matches diarized speech segments against enrolled speaker audio.

The project uses two model families:

- `faster-whisper` / Whisper large-v3 for ASR, LID, and NMT.
- `pyannote.audio` plus a WeSpeaker embedding model for SD and SID.

The repository also includes a pre-existing technical solution document, local runner scripts, dependency lock-style files, sample/generated CSV outputs, and a large compressed deliverable bundle.

## 2. Repository Layout

At the top level, the repository currently contains:

| Path | Purpose |
| --- | --- |
| `asr.py` | Root ASR implementation using `faster-whisper`; currently uses hardcoded local input/output paths in `__main__`. |
| `lid.py` | Root LID implementation using `faster-whisper`; currently uses hardcoded local input/output paths in `__main__`. |
| `nmt.py` | Root NMT implementation using `faster-whisper`; currently uses hardcoded relative paths. |
| `sd.py` | Root speaker diarization implementation using locally cached pyannote models. |
| `sid.py` | Root speaker identification implementation using pyannote diarization and speaker embeddings. |
| `sd2.py` | Alternative/experimental SD implementation that loads pyannote pipeline/model paths directly. |
| `sd-31oct-11nov.py` | Older commented SD implementation using `Pipeline.from_pretrained`. |
| `cli_utils.py` | Shared argument/env helpers, but the root version does not include every helper expected by the newer `15-nov-code-sharing-aigc` scripts. |
| `run_asr.sh` | Shell wrapper for root `asr.py`; sets `LD_LIBRARY_PATH` for cuDNN. |
| `run_lid.sh` | Shell wrapper for root `lid.py`; sets `LD_LIBRARY_PATH` for cuDNN. |
| `run_nmt.sh` | Shell wrapper for root `nmt.py`; sets `LD_LIBRARY_PATH` for cuDNN. |
| `run_sd.sh` | Shell wrapper for root `sd.py`; sets `LD_LIBRARY_PATH` for cuDNN. |
| `run_sid.sh` | Shell wrapper for root `sid.py`; sets `LD_LIBRARY_PATH`; currently contains an embedded Hugging Face token and should be cleaned before sharing. |
| `15-nov-code-sharing-aigc/` | Newer CLI-oriented versions of ASR/LID/NMT/SD/SID scripts. These are cleaner entrypoints but reference helper functions/modules that are not present in the visible root workspace. |
| `requirements-asr.txt` | ASR/LID/NMT dependency set, including PyTorch, torchaudio, faster-whisper, cuDNN, pandas, numpy, soundfile, and ffmpeg wrapper. |
| `requirements.txt` | Pyannote/SD/SID-oriented dependency set. |
| `12-nov-requirements.txt` | Older pinned Python environment, likely for pyannote stack. |
| `env311-requirements.txt` | Python 3.11 environment export with newer package versions. |
| `TECHNICAL_SOLUTION.md` | Existing high-level technical solution document focused on Dockerized deployment. |
| `Technical-Solutions-Vaani-ai.pdf` | PDF version of technical solution material. |
| `SD_04.csv`, `SD_04 copy.csv` | Generated speaker diarization outputs. |
| `final-dockerized-bundle.tar.gz` | Large compressed deliverable bundle. Current local archive listing reports truncation, so verify integrity before relying on it. |
| `sha-finaldockerized-bundle.txt` | SHA-256 checksum text for the compressed deliverable bundle. |

## 3. Project State and Important Caveats

The codebase has multiple iterations of the same pipelines. This is normal for a challenge submission repository, but it matters operationally.

### 3.1 Root Scripts

The root scripts are the versions invoked by the root `run_*.sh` wrappers:

- `run_asr.sh` -> `python asr.py`
- `run_lid.sh` -> `python lid.py`
- `run_nmt.sh` -> `python nmt.py`
- `run_sd.sh` -> `python sd.py`
- `run_sid.sh` -> `python sid.py`

These root scripts contain hardcoded paths such as:

- `/home/shailx/31-oct-submission/ps6_04`
- `/home/shailx/31-oct-submission/25-oct-output`
- `ps6_04`
- `ps6_nitish`
- `output`

Before running on a new machine or dataset, update these paths or migrate the scripts to the CLI pattern used under `15-nov-code-sharing-aigc/`.

### 3.2 Newer CLI-Oriented Scripts

The `15-nov-code-sharing-aigc/` directory contains more production-friendly scripts that accept arguments and environment variables. However, in the visible workspace they import helpers that are not present:

- `configure_hf_cache` is imported from `cli_utils`, but the root `cli_utils.py` does not define it.
- `pyannote_utils` is imported by `15-nov-code-sharing-aigc/sd.py` and `15-nov-code-sharing-aigc/sid.py`, but no visible `pyannote_utils.py` exists outside the compressed bundle listing.

As a result, treat `15-nov-code-sharing-aigc/` as the preferred interface design, but verify or restore the missing helper modules before using it directly.

### 3.3 Docker Assets

`TECHNICAL_SOLUTION.md` describes Docker Compose profiles and service stacks. The visible root workspace does not currently contain a `Dockerfile` or `docker-compose.yml`. Those files may have existed in the compressed deliverable bundle, but the local archive listing reported truncation. Before claiming a Docker bundle is complete, validate the archive checksum and inspect/extract the expected Docker files.

### 3.4 Security Caveat

`run_sid.sh` and `sd-31oct-11nov.py` contain a hardcoded Hugging Face token or commented token material. Do not share this repository externally until secrets are removed and the token is rotated.

## 4. High-Level Architecture

The solution is organized around independent batch-processing scripts. Each script scans an input audio directory, processes supported audio files, and writes a CSV output.

```text
                           Input Audio Directory
                                    |
                                    v
          +---------------------------------------------------+
          |              Batch Processing Entrypoints          |
          +---------------------------------------------------+
             |           |            |            |          |
             v           v            v            v          v
          ASR.py       LID.py       NMT.py       SD.py      SID.py
             |           |            |            |          |
             |           |            |            |          |
             +---- Whisper large-v3 --+            |          |
                                                   |          |
                                      pyannote segmentation   |
                                      WeSpeaker embeddings    |
                                                   |          |
                                                   +----------+
                                    |
                                    v
                             CSV Output Files
```

The model/runtime split is:

| Stack | Components | Main libraries | Main models |
| --- | --- | --- | --- |
| Whisper stack | ASR, LID, NMT | `faster-whisper`, `torch`, `torchaudio`, `pandas` | Whisper large-v3 via faster-whisper/CTranslate2 |
| Pyannote stack | SD, SID | `pyannote.audio`, `torch`, `torchaudio`, `numpy`, `pandas` | `pyannote/segmentation-3.0`, `pyannote/wespeaker-voxceleb-resnet34-LM` |

## 5. Data Model

### 5.1 Input Audio

The scripts recursively scan an audio directory with `Path.rglob("*")`.

Supported extensions vary slightly by component:

| Component | Supported extensions |
| --- | --- |
| ASR | `.wav`, `.mp3`, `.flac`, `.ogg` |
| LID | `.wav`, `.mp3`, `.flac`, `.ogg` |
| NMT | `.wav`, `.mp3`, `.flac`, `.ogg` |
| SD | `.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg` |
| SID | `.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg` |

Most scripts skip files whose names start with `ID`. This convention separates enrollment files from evaluation files.

### 5.2 Enrollment Audio for SID

Speaker identification expects enrollment files named with an enrollment prefix, usually `ID`. For example:

```text
ps6_04/
  enrollment_04/
    ID41.ogg
    ID42.wav
    ID43.wav
  ps6_04_001.wav
  ps6_04_003.mp3
```

The root `sid.py` recursively searches the same `audio_folder` for enrollment files whose file names start with `ID`. The speaker ID written to output is derived from the file stem, such as `ID41`.

### 5.3 Output Files

Each pipeline writes a CSV file. Naming conventions in the current scripts are:

| Component | Output filename |
| --- | --- |
| ASR | `ASR-<evaluation_id>.csv` |
| LID | `LID_<evaluation_id>.csv` |
| NMT | `NMT_<evaluation_id>.csv` |
| SD | `SD_<evaluation_id>.csv` |
| SID | `SID_<evaluation_id>.csv` |

Note the ASR filename uses a hyphen (`ASR-04.csv`), while the other tasks use underscores.

## 6. Component Documentation

## 6.1 Automatic Speech Recognition

### Purpose

ASR transcribes spoken audio into timestamped text segments.

### Implementation Files

- Root implementation: `asr.py`
- Newer CLI implementation: `15-nov-code-sharing-aigc/asr.py`
- Runner: `run_asr.sh`

### Model

The implementation uses:

```python
WhisperModel("large-v3", device=device, compute_type=compute_type)
```

On GPU, it uses:

- `device="cuda"`
- `compute_type="float16"`

On CPU, it falls back to:

- `device="cpu"`
- `compute_type="float32"`

### Runtime Flow

1. Configure the cuDNN library path if the Python `nvidia.cudnn` package is available.
2. Import PyTorch, pandas, and faster-whisper.
3. Detect CUDA availability.
4. Load Whisper large-v3.
5. Recursively find supported audio files.
6. Skip enrollment files whose names start with `ID`.
7. Call `model.transcribe(..., task="transcribe")`.
8. Write one CSV row per transcribed segment.

### Output Schema

```text
AudioFileName,Start TS,End TS,Transcript
```

Column definitions:

| Column | Description |
| --- | --- |
| `AudioFileName` | Base file name of the processed audio. |
| `Start TS` | Segment start time in seconds. |
| `End TS` | Segment end time in seconds. |
| `Transcript` | Recognized speech text for the segment. |

### Current Root Defaults

The root script currently uses:

```text
INPUT_AUDIO_DIR=/home/shailx/31-oct-submission/ps6_04
OUTPUT_CSV_DIR=/home/shailx/31-oct-submission/25-oct-output
EVALUATION_ID=04
```

### CLI-Oriented Defaults

The newer script supports:

```bash
python 15-nov-code-sharing-aigc/asr.py \
  --audio-dir ps6_04 \
  --output-dir output \
  --evaluation-id 04 \
  --model-id large-v3 \
  --beam-size 5 \
  --skip-prefix ID
```

It also supports environment variables:

| Variable | Purpose |
| --- | --- |
| `ASR_AUDIO_DIR` | Input audio directory. |
| `PIPELINE_AUDIO_DIR` | Shared input audio directory fallback. |
| `AUDIO_DIR` | Generic input audio directory fallback. |
| `ASR_OUTPUT_DIR` | ASR output directory. |
| `OUTPUT_DIR` | Generic output directory fallback. |
| `ASR_EVALUATION_ID` | Evaluation ID. |
| `ASR_MODEL_ID` | Whisper model ID or local model path. |
| `WHISPER_MODEL_ID` | Shared Whisper model ID fallback. |
| `ASR_HF_CACHE` | ASR Hugging Face cache path. |
| `HF_HOME` | Hugging Face home/cache path. |
| `HUGGINGFACE_HUB_CACHE` | Hugging Face Hub cache path. |
| `ASR_SKIP_PREFIX` | File prefix to skip. |
| `PIPELINE_SKIP_PREFIX` | Shared skip prefix fallback. |
| `ASR_BEAM_SIZE` | Beam size for decoding. |
| `PIPELINE_BEAM_SIZE` | Shared beam size fallback. |

## 6.2 Language Identification

### Purpose

LID detects the primary spoken language in each audio file and reports confidence at the segment level.

### Implementation Files

- Root implementation: `lid.py`
- Newer CLI implementation: `15-nov-code-sharing-aigc/lid.py`
- Runner: `run_lid.sh`

### Model

LID reuses Whisper large-v3 through faster-whisper. The script calls:

```python
segments, info = model.transcribe(str(audio_file), task="transcribe")
```

The detected language is read from:

```python
info.language
info.language_probability
```

### Language Mapping

The script maps ISO language codes to readable language names for common languages including:

- English
- Hindi
- Bengali
- Telugu
- Tamil
- Marathi
- Urdu
- Gujarati
- Kannada
- Malayalam
- Punjabi
- Odia
- Nepali
- French
- Spanish
- German
- Japanese
- Chinese
- Russian
- Arabic
- Korean
- Italian

If a code is not in the map, the script writes the uppercase code.

### Runtime Flow

1. Detect CUDA and select precision.
2. Load Whisper large-v3.
3. Discover supported audio files.
4. Skip files whose names start with `ID`.
5. Run Whisper transcription.
6. Read detected language metadata from the transcription result.
7. Write one row for each segment with language and confidence.

### Output Schema

```text
AudioFileName,DetectedLanguage,Confidence(%),StartTS,EndTS
```

Column definitions:

| Column | Description |
| --- | --- |
| `AudioFileName` | Base file name of the processed audio. |
| `DetectedLanguage` | Human-readable detected language. |
| `Confidence(%)` | Whisper language probability as a percentage. |
| `StartTS` | Segment start time in seconds. |
| `EndTS` | Segment end time in seconds. |

### Current Root Defaults

```text
INPUT_AUDIO_DIR=/home/shailx/31-oct-submission/ps6_04
OUTPUT_CSV_DIR=/home/shailx/31-oct-submission/25-oct-output
EVALUATION_ID=04
```

### CLI-Oriented Environment Variables

| Variable | Purpose |
| --- | --- |
| `LID_AUDIO_DIR` | Input audio directory. |
| `PIPELINE_AUDIO_DIR` | Shared input audio directory fallback. |
| `AUDIO_DIR` | Generic input audio directory fallback. |
| `LID_OUTPUT_DIR` | LID output directory. |
| `OUTPUT_DIR` | Generic output directory fallback. |
| `LID_EVALUATION_ID` | Evaluation ID. |
| `LID_MODEL_ID` | Whisper model ID or local model path. |
| `WHISPER_MODEL_ID` | Shared Whisper model ID fallback. |
| `LID_HF_CACHE` | LID Hugging Face cache path. |
| `ASR_HF_CACHE` | Shared cache fallback. |
| `HF_HOME` | Hugging Face home/cache path. |
| `HUGGINGFACE_HUB_CACHE` | Hugging Face Hub cache path. |
| `LID_SKIP_PREFIX` | File prefix to skip. |
| `ASR_SKIP_PREFIX` | Shared skip prefix fallback. |

## 6.3 Neural Machine Translation

### Purpose

NMT translates source speech directly into English text using Whisper's speech translation mode.

### Implementation Files

- Root implementation: `nmt.py`
- Newer CLI implementation: `15-nov-code-sharing-aigc/nmt.py`
- Runner: `run_nmt.sh`

### Model

The implementation uses Whisper large-v3 through faster-whisper:

```python
segments, info = model.transcribe(
    str(audio_file),
    task="translate",
    beam_size=5,
)
```

### Runtime Flow

1. Load Whisper large-v3 on CUDA using float16 in the root script.
2. Discover supported audio files recursively.
3. Skip files whose names start with `ID`.
4. Run transcription with `task="translate"`.
5. Write one output row per translated segment.

### Output Schema

```text
AudioFileName,Start TS,End TS,Translation
```

Column definitions:

| Column | Description |
| --- | --- |
| `AudioFileName` | Base file name of the processed audio. |
| `Start TS` | Segment start time in seconds. |
| `End TS` | Segment end time in seconds. |
| `Translation` | English translation text. |

### Current Root Defaults

```text
audio_folder=ps6_04
evaluation_id=04
output_dir=31-oct-output
output_file=31-oct-output/NMT_04.csv
```

### CLI-Oriented Environment Variables

| Variable | Purpose |
| --- | --- |
| `NMT_AUDIO_DIR` | Input audio directory. |
| `PIPELINE_AUDIO_DIR` | Shared input audio directory fallback. |
| `AUDIO_DIR` | Generic input audio directory fallback. |
| `NMT_OUTPUT_DIR` | NMT output directory. |
| `OUTPUT_DIR` | Generic output directory fallback. |
| `NMT_EVALUATION_ID` | Evaluation ID. |
| `NMT_MODEL_ID` | Whisper model ID or local model path. |
| `WHISPER_MODEL_ID` | Shared Whisper model ID fallback. |
| `NMT_HF_CACHE` | NMT Hugging Face cache path. |
| `ASR_HF_CACHE` | Shared cache fallback. |
| `HF_HOME` | Hugging Face home/cache path. |
| `HUGGINGFACE_HUB_CACHE` | Hugging Face Hub cache path. |
| `NMT_SKIP_PREFIX` | File prefix to skip. |
| `ASR_SKIP_PREFIX` | Shared skip prefix fallback. |
| `NMT_BEAM_SIZE` | Beam size for decoding. |
| `ASR_BEAM_SIZE` | Shared beam size fallback. |

## 6.4 Speaker Diarization

### Purpose

Speaker diarization answers the question: who spoke when? It segments each audio file into speaker-attributed time intervals.

### Implementation Files

- Root implementation: `sd.py`
- Alternative implementation: `sd2.py`
- Older/commented implementation: `sd-31oct-11nov.py`
- Newer CLI implementation: `15-nov-code-sharing-aigc/sd.py`
- Runner: `run_sd.sh`

### Models

The root SD implementation uses:

```text
pyannote/segmentation-3.0
pyannote/wespeaker-voxceleb-resnet34-LM
```

The script expects models to be cached under:

```text
~/.cache/torch/pyannote/
  models--pyannote--segmentation-3.0/
  models--pyannote--wespeaker-voxceleb-resnet34-LM/
```

It loads the models with:

```python
Model.from_pretrained(..., use_auth_token=False, local_files_only=True)
```

This means the runtime is intended to be offline once the model cache is already populated.

### Pipeline Configuration

The root diarization pipeline uses:

```python
SpeakerDiarization(
    segmentation=segmentation_model,
    embedding=embedding_model,
    clustering="AgglomerativeClustering",
)
```

Current clustering parameters:

```text
method=centroid
min_cluster_size=12
threshold=0.7045654963945799
min_duration_off=0.0
```

### Runtime Flow

1. Locate cached pyannote model snapshot directories.
2. Load segmentation and embedding models locally.
3. Build a `SpeakerDiarization` pipeline.
4. Instantiate the clustering and segmentation parameters.
5. Move the pipeline to CUDA if available.
6. Recursively discover audio files.
7. Skip files whose names start with `ID`.
8. Run diarization per file.
9. Write one output row per speaker segment.

### Output Schema

```text
AudioFileName,Speaker,StartTS,EndTS,Duration
```

Column definitions:

| Column | Description |
| --- | --- |
| `AudioFileName` | Base file name of the processed audio. |
| `Speaker` | Anonymous speaker cluster label, such as `Speaker01` or `SPEAKER_01`. |
| `StartTS` | Segment start time in seconds. |
| `EndTS` | Segment end time in seconds. |
| `Duration` | Segment duration in seconds. |

### Current Root Defaults

```text
audio_folder=ps6_nitish
output_csv=SD_04.csv
```

This differs from the evaluation ID/path conventions used by other scripts. Update it before reuse.

### CLI-Oriented Environment Variables

| Variable | Purpose |
| --- | --- |
| `SD_AUDIO_DIR` | Input audio directory. |
| `PIPELINE_AUDIO_DIR` | Shared input audio directory fallback. |
| `AUDIO_DIR` | Generic input audio directory fallback. |
| `SD_OUTPUT_DIR` | SD output directory. |
| `OUTPUT_DIR` | Generic output directory fallback. |
| `SD_EVALUATION_ID` | Evaluation ID. |
| `SD_PYANNOTE_CACHE` | Pyannote model cache directory. |
| `PYANNOTE_CACHE` | Shared pyannote cache fallback. |
| `SD_SEGMENTATION_MODEL` | Segmentation model ID. |
| `SD_EMBEDDING_MODEL` | Embedding model ID. |
| `SD_CLUSTER_THRESHOLD` | Agglomerative clustering threshold. |
| `SD_MIN_CLUSTER_SIZE` | Minimum cluster size. |
| `SD_SKIP_PREFIX` | File prefix to skip. |
| `PIPELINE_SKIP_PREFIX` | Shared skip prefix fallback. |

## 6.5 Speaker Identification

### Purpose

Speaker identification matches speech segments in evaluation audio against enrolled speaker samples. It extends diarization by adding known speaker identities.

### Implementation Files

- Root implementation: `sid.py`
- Newer CLI implementation: `15-nov-code-sharing-aigc/sid.py`
- Runner: `run_sid.sh`

### Models

SID uses the same pyannote segmentation and WeSpeaker embedding models as SD:

```text
pyannote/segmentation-3.0
pyannote/wespeaker-voxceleb-resnet34-LM
```

### Algorithm

SID has two phases.

### Enrollment Phase

1. Find enrollment files whose file names start with the enrollment prefix, usually `ID`.
2. Run diarization on each enrollment file.
3. For each speech segment:
   - Clip segment boundaries to the actual audio duration.
   - Skip segments shorter than the minimum duration.
   - Crop the waveform.
   - Extract a speaker embedding.
4. Use up to `max_enrollment_segments` valid speech segments.
5. Average embeddings for the enrollment file.
6. Normalize the averaged embedding.
7. Store it by enrollment ID, such as `ID41`.

Root defaults:

```text
max_enrollment_segments=5
min_segment_duration=1.0 second
```

### Evaluation Phase

1. Find evaluation audio files by excluding file names that start with the skip prefix.
2. Run diarization once per evaluation file.
3. Extract embeddings for each diarized segment.
4. Compare each segment embedding against each enrollment embedding using cosine similarity.
5. If similarity is at least the configured threshold, write a match row.

Root default:

```text
similarity_threshold=0.80
```

### Output Schema

```text
AudioFileName,Speaker,Confidence,StartTS,EndTS
```

Column definitions:

| Column | Description |
| --- | --- |
| `AudioFileName` | Base file name of the processed evaluation audio. |
| `Speaker` | Enrolled speaker ID derived from enrollment file stem, such as `ID41`. |
| `Confidence` | Integer cosine similarity percentage, such as `84`. |
| `StartTS` | Matching segment start time in seconds. |
| `EndTS` | Matching segment end time in seconds. |

### Current Root Defaults

```text
audio_folder=ps6_04
evaluation_id=04
enrollment_folder=ps6_04
similarity_threshold=0.80
output_dir=output
output_file=output/SID_04.csv
```

### CLI-Oriented Environment Variables

| Variable | Purpose |
| --- | --- |
| `SID_AUDIO_DIR` | Input audio directory containing enrollment and evaluation audio. |
| `PIPELINE_AUDIO_DIR` | Shared input audio directory fallback. |
| `AUDIO_DIR` | Generic input audio directory fallback. |
| `SID_OUTPUT_DIR` | SID output directory. |
| `OUTPUT_DIR` | Generic output directory fallback. |
| `SID_EVALUATION_ID` | Evaluation ID. |
| `SID_PYANNOTE_CACHE` | Pyannote model cache directory. |
| `PYANNOTE_CACHE` | Shared pyannote cache fallback. |
| `SID_SEGMENTATION_MODEL` | Segmentation model ID. |
| `SID_EMBEDDING_MODEL` | Embedding model ID. |
| `SID_ENROLLMENT_PREFIX` | Prefix used to identify enrollment files. |
| `SID_SKIP_PREFIX` | Prefix used to skip enrollment files during evaluation. |
| `SD_SKIP_PREFIX` | Shared skip prefix fallback. |
| `SID_SIMILARITY_THRESHOLD` | Cosine similarity threshold. |
| `SID_MAX_ENROLLMENT_SEGMENTS` | Number of enrollment speech segments to average. |
| `SID_MIN_SEGMENT_DURATION` | Minimum duration required for embedding extraction. |
| `SID_CLUSTER_THRESHOLD` | Diarization clustering threshold. |
| `SID_MIN_CLUSTER_SIZE` | Diarization minimum cluster size. |

## 7. Shared Runtime Utilities

### 7.1 cuDNN Library Path Handling

The root shell wrappers set:

```bash
LD_LIBRARY_PATH=<python nvidia.cudnn package lib path>:$LD_LIBRARY_PATH
```

The root `asr.py` also attempts to self-restart after discovering the cuDNN library path. This is intended to prevent runtime import errors from CTranslate2/PyTorch when cuDNN shared libraries are installed as Python wheels rather than system packages.

### 7.2 `cli_utils.py`

The visible root `cli_utils.py` provides:

| Function | Purpose |
| --- | --- |
| `first_env` | Return the first non-empty environment variable from a list. |
| `expand_path` | Expand `~` and environment variables in paths. |
| `path_argument` | Argparse helper for path expansion. |
| `add_common_io_arguments` | Add common `--audio-dir`, `--output-dir`, and `--evaluation-id` arguments to a parser. |

The newer `15-nov-code-sharing-aigc` scripts expect an additional helper:

```python
configure_hf_cache
```

That function should set cache-related environment variables such as `HF_HOME` or `HUGGINGFACE_HUB_CACHE` consistently before loading models.

### 7.3 Missing `pyannote_utils.py`

The newer SD/SID scripts expect:

```python
build_diarization_pipeline
build_embedding_inference
```

These should be provided by `pyannote_utils.py`. Based on the root scripts, the helper should:

1. Resolve the pyannote cache directory.
2. Load segmentation and embedding models with `local_files_only=True`.
3. Instantiate `SpeakerDiarization` with agglomerative clustering.
4. Move the pipeline to CUDA when available.
5. Build an `Inference` object for whole-window speaker embeddings.

## 8. Installation and Environment Setup

## 8.1 System Dependencies

Recommended host dependencies:

- Python 3.10 or 3.11 depending on selected lock file.
- FFmpeg installed on the system path.
- NVIDIA driver and CUDA-compatible GPU for practical performance.
- Enough disk space for Whisper and pyannote model caches.

Validate basic tools:

```bash
python --version
ffmpeg -version
nvidia-smi
```

## 8.2 Whisper Stack Environment

For ASR/LID/NMT, use `requirements-asr.txt`:

```bash
python -m venv .venv-asr
source .venv-asr/bin/activate
pip install --upgrade pip
pip install -r requirements-asr.txt
```

Main packages:

```text
torch==2.6.0
torchvision==0.21.0
torchaudio==2.6.0
faster-whisper==1.1.1
nvidia-cudnn-cu12>=9.0.0
pandas>=2.0,<3.0
numpy>=1.24,<2.0
soundfile>=0.12.1
ffmpeg-python>=0.2.0
```

## 8.3 Pyannote Stack Environment

For SD/SID, use `requirements.txt` or one of the pinned environment exports:

```bash
python -m venv .venv-pyannote
source .venv-pyannote/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Main packages:

```text
pyannote.audio==3.1.0
pyannote.pipeline==3.0.1
soundfile>=0.12.1
numpy>=1.24,<2.0
scipy>=1.10.0
librosa>=0.10.2
numba>=0.58
tqdm>=4.66.0
pandas>=2.0.0
```

Important: Do not blindly mix the ASR and pyannote requirements in one environment unless you have validated dependency compatibility. PyTorch, numpy, pyannote, and torchaudio versions are sensitive to each other.

## 9. Model Caching and Offline Operation

## 9.1 Whisper Cache

The Whisper stack uses faster-whisper with model ID `large-v3`. Depending on faster-whisper resolution, this downloads a CTranslate2-compatible Whisper large-v3 model to the Hugging Face cache.

Common cache variables:

```bash
export HF_HOME=/path/to/cache/huggingface
export HUGGINGFACE_HUB_CACHE=/path/to/cache/huggingface/hub
```

The newer CLI scripts are designed to support an explicit `--hf-cache` option, but the helper function currently needs to be restored.

## 9.2 Pyannote Cache

The pyannote stack is configured for local-only model loading:

```python
local_files_only=True
use_auth_token=False
```

Expected cache shape:

```text
~/.cache/torch/pyannote/
  models--pyannote--segmentation-3.0/
    snapshots/
      <snapshot-hash>/
  models--pyannote--wespeaker-voxceleb-resnet34-LM/
    snapshots/
      <snapshot-hash>/
```

If the cache is missing, SD and SID fail before processing audio.

## 9.3 Pre-Seeding Models

On an internet-connected machine:

1. Authenticate with Hugging Face if required by model licenses.
2. Download or run each model once.
3. Copy the populated cache directories to the offline environment.
4. Ensure the runtime user can read the cache.

Avoid embedding Hugging Face tokens in scripts. Use environment variables, a local secret manager, or a one-time authenticated cache preparation step.

## 10. Running the Pipelines

## 10.1 Running Root Scripts

Before running, update the hardcoded input/output paths in each root script.

Then execute:

```bash
./run_asr.sh
./run_lid.sh
./run_nmt.sh
./run_sd.sh
./run_sid.sh
```

If scripts are not executable:

```bash
chmod +x run_asr.sh run_lid.sh run_nmt.sh run_sd.sh run_sid.sh
```

## 10.2 Running the Newer CLI Scripts

After restoring `configure_hf_cache` and `pyannote_utils.py`, use commands like:

```bash
python 15-nov-code-sharing-aigc/asr.py \
  --audio-dir ps6_04 \
  --output-dir output/asr \
  --evaluation-id 04
```

```bash
python 15-nov-code-sharing-aigc/lid.py \
  --audio-dir ps6_04 \
  --output-dir output/lid \
  --evaluation-id 04
```

```bash
python 15-nov-code-sharing-aigc/nmt.py \
  --audio-dir ps6_04 \
  --output-dir output/nmt \
  --evaluation-id 04
```

```bash
python 15-nov-code-sharing-aigc/sd.py \
  --audio-dir ps6_04 \
  --output-dir output/sd \
  --evaluation-id 04 \
  --pyannote-cache ~/.cache/torch/pyannote
```

```bash
python 15-nov-code-sharing-aigc/sid.py \
  --audio-dir ps6_04 \
  --output-dir output/sid \
  --evaluation-id 04 \
  --pyannote-cache ~/.cache/torch/pyannote \
  --enrollment-prefix ID \
  --similarity-threshold 0.80
```

## 11. End-to-End Batch Workflow

A typical evaluation run is:

1. Prepare a dataset directory.
2. Place enrollment files under the dataset tree with names beginning with `ID`.
3. Place evaluation audio files under the same dataset tree.
4. Ensure model caches exist.
5. Run ASR to produce `ASR-04.csv`.
6. Run LID to produce `LID_04.csv`.
7. Run NMT to produce `NMT_04.csv`.
8. Run SD to produce `SD_04.csv`.
9. Run SID to produce `SID_04.csv`.
10. Validate schemas, row counts, and timestamps.
11. Package the output CSVs for submission.

Recommended directory convention:

```text
project/
  input/
    ps6_04/
      enrollment_04/
        ID41.wav
        ID42.wav
      ps6_04_001.wav
      ps6_04_003.mp3
  output/
    asr/
    lid/
    nmt/
    sd/
    sid/
  cache/
    huggingface/
    pyannote/
```

## 12. Validation Checklist

Use this checklist before a final run or submission.

### 12.1 Input Validation

- Audio directory exists.
- Audio files use supported extensions.
- Enrollment files start with `ID` or the configured enrollment prefix.
- Evaluation files do not unintentionally start with the skip prefix.
- Audio can be decoded by FFmpeg/torchaudio.

### 12.2 Model Validation

- Whisper model loads successfully.
- Pyannote segmentation model exists in local cache.
- Pyannote embedding model exists in local cache.
- CUDA is detected where expected.
- CPU fallback is acceptable only for small tests.

### 12.3 Output Validation

- Each expected CSV exists.
- CSV headers match the required schema.
- Timestamps are numeric and non-negative.
- `EndTS` is greater than `StartTS`.
- Empty outputs are investigated, not blindly submitted.
- SID output contains matches only when confidence threshold is appropriate.

### 12.4 Reproducibility Validation

- Record dependency file used.
- Record model IDs and snapshot hashes.
- Record threshold values.
- Record evaluation ID.
- Archive the exact scripts used for the run.

## 13. Troubleshooting

### 13.1 CUDA or cuDNN Import Errors

Symptoms:

- Import errors from PyTorch, CTranslate2, or cuDNN.
- `libcudnn` shared library not found.

Actions:

1. Run the appropriate `run_*.sh` wrapper so `LD_LIBRARY_PATH` is set.
2. Verify the `nvidia-cudnn-cu12` Python package is installed.
3. Check `nvidia-smi`.
4. Confirm PyTorch CUDA build matches the installed driver.

### 13.2 Whisper Model Download or Cache Errors

Symptoms:

- faster-whisper cannot resolve `large-v3`.
- Runtime attempts network access in an offline environment.

Actions:

1. Pre-seed Hugging Face cache.
2. Set `HF_HOME` and `HUGGINGFACE_HUB_CACHE`.
3. Use a local model path instead of `large-v3` if necessary.

### 13.3 Pyannote Model Cache Missing

Symptoms:

- `FileNotFoundError` for local model snapshots.
- `local_files_only=True` fails.

Actions:

1. Download models on an internet-connected machine.
2. Copy cache to `~/.cache/torch/pyannote`.
3. Verify `models--pyannote--segmentation-3.0/snapshots` exists.
4. Verify `models--pyannote--wespeaker-voxceleb-resnet34-LM/snapshots` exists.

### 13.4 Empty ASR/LID/NMT Outputs

Common causes:

- Audio directory path is wrong.
- Files have unsupported extensions.
- Files are skipped because they start with `ID`.
- Model failed to load.
- Audio decoding failed.

### 13.5 Empty SID Output

Common causes:

- No enrollment files found.
- Enrollment files are too short or contain no detected speech.
- Similarity threshold is too high.
- Diarization produced no usable segments.
- Embedding extraction failed for short segments.

Tuning guidance:

```text
Too many false matches: increase threshold toward 0.85-0.90.
Too few matches: decrease threshold toward 0.75-0.80.
```

### 13.6 Truncated Deliverable Archive

The local `final-dockerized-bundle.tar.gz` listing reported a truncation error during inspection. Validate before sharing or deploying:

```bash
shasum -a 256 final-dockerized-bundle.tar.gz
cat sha-finaldockerized-bundle.txt
```

If the computed hash differs from the expected hash, recreate or recopy the archive.

## 14. Security and Compliance

### 14.1 Secrets

Do not commit or share Hugging Face tokens in source files or shell scripts. This repository currently includes token material in shell/commented code and should be cleaned.

Required actions:

1. Remove hardcoded tokens from scripts.
2. Rotate the exposed token in Hugging Face.
3. Use environment variables or a secrets manager for future authenticated downloads.
4. Avoid placing `.env` files with secrets in deliverables.

### 14.2 Data Privacy

Audio data can contain personally identifiable information, biometric voiceprints, and sensitive speech content. Treat input audio, generated transcripts, and speaker embeddings as sensitive artifacts.

Recommended controls:

- Store datasets in access-controlled directories.
- Do not upload audio or outputs to third-party services unless approved.
- Delete temporary files after processing.
- Restrict access to speaker embedding caches and outputs.

### 14.3 Offline Execution

The pyannote scripts intentionally use `local_files_only=True` to support offline execution. For strict offline environments, validate that no network calls are attempted during runtime.

## 15. Performance Notes

Performance depends on:

- GPU model and VRAM.
- Audio duration.
- Audio quality.
- Number of speakers.
- Beam size for Whisper decoding.
- Diarization clustering complexity.
- Whether files are processed sequentially or in parallel.

Expected behavior:

- Whisper workloads should be much faster on GPU with float16.
- SD/SID are generally slower than ASR/LID because they include segmentation, embedding extraction, and clustering.
- SID is slower than SD because it performs enrollment embedding extraction and segment-to-enrollment comparisons.

## 16. Recommended Refactoring Plan

To make this repository production-ready, apply these changes in order:

1. Remove secrets and rotate exposed tokens.
2. Restore or recreate `pyannote_utils.py`.
3. Add `configure_hf_cache` to `cli_utils.py`.
4. Standardize all scripts on argparse and environment variables.
5. Remove hardcoded local absolute paths from root scripts.
6. Standardize output naming (`ASR_04.csv` vs `ASR-04.csv`) if the evaluation spec permits.
7. Add one `README.md` quickstart and keep this file as the deep documentation.
8. Add smoke tests for file discovery and CSV schemas.
9. Add a sample `.env.example` without secrets.
10. Recreate and validate the Docker bundle.
11. Add Dockerfile and Compose files to source control if Docker deployment is a requirement.
12. Add a reproducibility manifest containing model versions, thresholds, and dependency hashes.

## 17. Suggested Production Directory Contract

For cleaner operations, standardize the runtime contract as:

```text
/app
  asr.py
  lid.py
  nmt.py
  sd.py
  sid.py
  cli_utils.py
  pyannote_utils.py
/data/audio
/data/output/asr
/data/output/lid
/data/output/nmt
/data/output/sd
/data/output/sid
/cache/huggingface
/cache/pyannote
```

Then configure via environment:

```bash
export PIPELINE_AUDIO_DIR=/data/audio
export OUTPUT_DIR=/data/output
export PIPELINE_EVALUATION_ID=04
export PIPELINE_SKIP_PREFIX=ID
export WHISPER_MODEL_ID=large-v3
export HF_HOME=/cache/huggingface
export PYANNOTE_CACHE=/cache/pyannote
```

Component-specific output directories are still preferable:

```bash
export ASR_OUTPUT_DIR=/data/output/asr
export LID_OUTPUT_DIR=/data/output/lid
export NMT_OUTPUT_DIR=/data/output/nmt
export SD_OUTPUT_DIR=/data/output/sd
export SID_OUTPUT_DIR=/data/output/sid
```

## 18. Dockerization Notes

The existing technical solution describes a two-stack Docker deployment:

- Whisper stack for ASR/LID/NMT.
- Pyannote stack for SD/SID.

That architecture is sound because the dependency profiles differ. Whisper and pyannote can require different PyTorch, torchaudio, numpy, and CUDA-compatible package versions.

Recommended container design:

| Image | Contains | Entrypoints |
| --- | --- | --- |
| `speech-whisper` | faster-whisper, PyTorch, cuDNN, ffmpeg | ASR, LID, NMT |
| `speech-pyannote` | pyannote.audio, PyTorch, torchaudio, ffmpeg | SD, SID |

Recommended mount contract:

```text
Input audio: read-only mount at /data/audio
Outputs: writable mount at /data/output/<task>
Whisper cache: /cache/huggingface
Pyannote cache: /cache/pyannote
```

Recommended GPU runtime check:

```bash
docker run --rm --gpus all nvidia/cuda:12.5.1-base-ubuntu22.04 nvidia-smi
```

Because Docker files are not visible in the current workspace, treat Docker execution as design documentation until the deliverable bundle is verified or Docker source files are restored.

## 19. File-by-File Engineering Notes

### `asr.py`

Strengths:

- Handles CUDA vs CPU.
- Handles cuDNN path restart.
- Produces clean timestamped transcript CSV.

Risks:

- Hardcoded paths.
- Model ID hardcoded to `large-v3`.
- No command-line interface in root version.
- Supported extensions omit `.m4a`.

### `lid.py`

Strengths:

- Clear language mapping.
- Includes confidence percentage.
- Uses GPU when available.

Risks:

- Hardcoded paths.
- Language confidence is file-level metadata repeated for each segment.
- Supported extensions omit `.m4a`.

### `nmt.py`

Strengths:

- Simple direct audio-to-English translation.
- Produces timestamped segment outputs.

Risks:

- Assumes CUDA only in root version.
- Hardcoded paths.
- Minimal error/context logging.
- No CPU fallback in root version.

### `sd.py`

Strengths:

- Local-only pyannote loading supports offline use.
- Explicit clustering configuration.
- Outputs duration per segment.

Risks:

- Assumes snapshot folders exist before checking for empty lists.
- Hardcoded audio folder and output file.
- Very short diarization segments can appear, as seen in generated output.

### `sid.py`

Strengths:

- Clear enrollment and evaluation separation.
- Clips segment boundaries to audio duration.
- Averages multiple enrollment embeddings.
- Uses cosine similarity thresholding.

Risks:

- Hardcoded paths and thresholds.
- Recomputes audio duration in helper calls.
- Similarity threshold likely needs dataset-specific tuning.
- Enrollment discovery assumes enrollment files are under the same audio tree.

### `15-nov-code-sharing-aigc/*.py`

Strengths:

- Better CLI and environment variable design.
- Cleaner runtime configuration.
- Better fit for Docker or batch automation.

Risks:

- Missing helper dependencies in the visible workspace.
- Need smoke testing after restoring helpers.

## 20. Minimum Acceptance Criteria

The project should be considered operational when all of the following are true:

1. No hardcoded secrets remain.
2. ASR runs on a small audio sample and writes a valid `ASR-<id>.csv`.
3. LID runs on a small audio sample and writes a valid `LID_<id>.csv`.
4. NMT runs on a small audio sample and writes a valid `NMT_<id>.csv`.
5. SD runs on a small audio sample and writes a valid `SD_<id>.csv`.
6. SID runs with at least one enrollment file and writes a valid `SID_<id>.csv`.
7. All scripts can be configured without editing source code.
8. Model caches can be pre-seeded and used offline.
9. Dependency environments are reproducible.
10. Docker assets are restored or the documentation no longer claims Docker is available from source.

## 21. Glossary

| Term | Meaning |
| --- | --- |
| ASR | Automatic Speech Recognition, speech-to-text transcription. |
| LID | Language Identification, spoken language detection. |
| NMT | Neural Machine Translation, here implemented as speech-to-English translation. |
| SD | Speaker Diarization, anonymous speaker turn segmentation. |
| SID | Speaker Identification, matching segments to enrolled speakers. |
| Enrollment | Reference audio used to create a known speaker embedding. |
| Embedding | Numeric vector representation of speaker voice characteristics. |
| Cosine similarity | Similarity metric used to compare normalized speaker embeddings. |
| Beam size | Decoding search width for Whisper transcription/translation. |
| HF cache | Hugging Face model cache directory. |
| Local-only loading | Loading models from disk without network access. |

