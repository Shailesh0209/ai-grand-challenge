import argparse
import csv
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

def translate_audio(
    *,
    audio_dir: Path,
    output_dir: Path,
    evaluation_id: str,
    model_id: str,
    hf_cache: Optional[Path],
    skip_prefix: str,
    beam_size: int,
):
    configure_hf_cache(hf_cache)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "float32"
    model = WhisperModel(model_id, device=device, compute_type=compute_type)

    audio_files = [f
                   for f in Path(audio_dir).rglob("*")
                   if f.is_file()
                   and f.suffix.lower() in ['.wav', '.mp3', '.flac', '.ogg']
                   and not (skip_prefix and f.name.startswith(skip_prefix))]

    print(f"Found {len(audio_files)} audio files to process")

    output_data = [["AudioFileName", "Start TS", "End TS", "Translation"]]

    for idx, audio_file in enumerate(audio_files, 1):
        print(f"[{idx}/{len(audio_files)}] Processing: {audio_file.name}")

        try:
            segments, _ = model.transcribe(
                str(audio_file),
                task="translate",
                beam_size=beam_size,
            )

            for segment in segments:
                output_data.append([
                    audio_file.name,
                    f"{segment.start:07.3f}",
                    f"{segment.end:07.3f}",
                    segment.text.strip()
                ])

        except Exception as e:
            print(f"  Error: {e}")
            continue

    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / f"NMT_{evaluation_id}.csv"

    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(output_data)

    print(f"\nComplete! {len(output_data) - 1} segments written to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neural machine translation using faster-whisper")
    add_common_io_arguments(
        parser,
        defaults={
            "audio_dir": "ps6_04",
            "output_dir": "output",
            "evaluation_id": "04",
        },
        audio_env=("NMT_AUDIO_DIR", "PIPELINE_AUDIO_DIR", "AUDIO_DIR"),
        output_env=("NMT_OUTPUT_DIR", "OUTPUT_DIR"),
        eval_env=("NMT_EVALUATION_ID", "PIPELINE_EVALUATION_ID", "EVALUATION_ID"),
    )

    model_default = first_env(("NMT_MODEL_ID", "WHISPER_MODEL_ID"), default="large-v3")
    hf_cache_default = first_env(("NMT_HF_CACHE", "ASR_HF_CACHE", "HF_HOME", "HUGGINGFACE_HUB_CACHE"))
    skip_default = first_env(("NMT_SKIP_PREFIX", "ASR_SKIP_PREFIX"), default="ID") or ""
    beam_env = first_env(("NMT_BEAM_SIZE", "ASR_BEAM_SIZE"), default=None)
    try:
        beam_default = int(beam_env) if beam_env is not None else 5
    except ValueError:
        beam_default = 5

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
    parser.add_argument(
        "--beam-size",
        type=int,
        default=beam_default,
        help="Beam size passed to faster-whisper",
    )

    args = parser.parse_args()

    if args.audio_dir is None or not Path(args.audio_dir).exists():
        raise FileNotFoundError(f"Audio directory not found: {args.audio_dir}")
    if args.output_dir is None:
        raise ValueError("--output-dir must be provided")
    if not args.evaluation_id:
        raise ValueError("--evaluation-id must be provided")

    translate_audio(
        audio_dir=args.audio_dir,
        output_dir=args.output_dir,
        evaluation_id=args.evaluation_id,
        model_id=args.model_id,
        hf_cache=args.hf_cache,
        skip_prefix=args.skip_prefix,
        beam_size=args.beam_size,
    )