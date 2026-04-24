import argparse
import csv
import os
from pathlib import Path
from typing import Optional

import torch
from faster_whisper import WhisperModel

from cli_utils import (
    add_common_io_arguments,
    configure_hf_cache,
    first_env,
    path_argument,
)

# Mapping from ISO language codes to full names
LANGUAGE_MAP = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
    "te": "Telugu",
    "ta": "Tamil",
    "mr": "Marathi",
    "ur": "Urdu",
    "gu": "Gujarati",
    "kn": "Kannada",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "or": "Odia",
    "ne": "Nepali",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "ja": "Japanese",
    "zh": "Chinese",
    "ru": "Russian",
    "ar": "Arabic",
    "ko": "Korean",
    "it": "Italian",
}


def language_identification(
    *,
    audio_dir: Path,
    output_dir: Path,
    evaluation_id: str,
    model_id: str,
    hf_cache: Optional[Path],
    skip_prefix: str,
):
    """
    Identifies the language of each audio file using faster-whisper large-v3.
    Saves results (including confidence, timestamps, and filenames) to CSV.
    """
    print("Initializing faster-whisper large-v3...")

    # Detect GPU and set precision
    if torch.cuda.is_available():
        device = "cuda"
        compute_type = "float16"
        print("GPU detected. Using CUDA with float16 precision.")
    else:
        device = "cpu"
        compute_type = "float32"
        print("No GPU found. Using CPU with float32 precision.")

    configure_hf_cache(hf_cache)

    try:
        model = WhisperModel(model_id, device=device, compute_type=compute_type)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Try: pip install faster-whisper")
        return

    audio_folder = audio_dir
    supported_extensions = ['.wav', '.mp3', '.flac', '.ogg']

    audio_files = [
        f for f in audio_folder.rglob("*")
        if f.is_file()
        and f.suffix.lower() in supported_extensions
        and not (skip_prefix and f.name.startswith(skip_prefix))
    ]

    if not audio_files:
        print(f"No valid audio files found in '{audio_dir}' (excluding {skip_prefix!r}).")
        return

    print(f"Found {len(audio_files)} audio file(s) (excluding ID*).")

    # Prepare CSV data
    output_data = [["AudioFileName", "DetectedLanguage", "Confidence(%)", "StartTS", "EndTS"]]

    # Process each file
    for idx, audio_file in enumerate(audio_files, 1):
        print(f"[{idx}/{len(audio_files)}] Processing: {audio_file.name}")

        try:
            # Perform LID (and get segments)
            segments, info = model.transcribe(str(audio_file), task="transcribe")

            # Map language code to name
            detected_lang = LANGUAGE_MAP.get(info.language, info.language.upper())
            confidence = round(info.language_probability * 100, 2)

            for segment in segments:
                output_data.append([
                    audio_file.name,
                    detected_lang,
                    confidence,
                    f"{segment.start:07.3f}",
                    f"{segment.end:07.3f}"
                ])

        except Exception as e:
            print(f"Error processing {audio_file.name}: {e}")
            continue

    # Save to CSV
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"LID_{evaluation_id}.csv"

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(output_data)

    print(f"Completed! {len(output_data) - 1} rows written to: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Language identification using faster-whisper")
    add_common_io_arguments(
        parser,
        defaults={
            "audio_dir": "ps6_04",
            "output_dir": "output",
            "evaluation_id": "04",
        },
        audio_env=("LID_AUDIO_DIR", "PIPELINE_AUDIO_DIR", "AUDIO_DIR"),
        output_env=("LID_OUTPUT_DIR", "OUTPUT_DIR"),
        eval_env=("LID_EVALUATION_ID", "PIPELINE_EVALUATION_ID", "EVALUATION_ID"),
    )

    model_default = first_env(("LID_MODEL_ID", "WHISPER_MODEL_ID"), default="large-v3")
    hf_cache_default = first_env(("LID_HF_CACHE", "ASR_HF_CACHE", "HF_HOME", "HUGGINGFACE_HUB_CACHE"))
    skip_default = first_env(("LID_SKIP_PREFIX", "ASR_SKIP_PREFIX"), default="ID") or ""

    parser.add_argument(
        "--model-id",
        default=model_default,
        help="Whisper model identifier or local path",
    )
    parser.add_argument(
        "--hf-cache",
        type=path_argument,
        default=path_argument(hf_cache_default) if hf_cache_default else None,
        help="Optional Hugging Face cache directory to use/share",
    )
    parser.add_argument(
        "--skip-prefix",
        default=skip_default,
        help="Skip audio files whose filename starts with this prefix",
    )

    args = parser.parse_args()

    if args.audio_dir is None or not Path(args.audio_dir).exists():
        raise FileNotFoundError(f"Audio directory not found: {args.audio_dir}")
    if args.output_dir is None:
        raise ValueError("--output-dir must be provided")
    if not args.evaluation_id:
        raise ValueError("--evaluation-id must be provided")

    language_identification(
        audio_dir=args.audio_dir,
        output_dir=args.output_dir,
        evaluation_id=args.evaluation_id,
        model_id=args.model_id,
        hf_cache=args.hf_cache,
        skip_prefix=args.skip_prefix,
    )
