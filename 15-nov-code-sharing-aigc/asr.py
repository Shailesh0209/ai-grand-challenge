import argparse
import os
import sys
from pathlib import Path
from typing import Optional

if "CUDNN_CONFIGURED" not in os.environ:
    try:
        import nvidia.cudnn

        cudnn_path = Path(nvidia.cudnn.__path__[0]) / "lib"
        if cudnn_path.exists():
            env = os.environ.copy()
            env["LD_LIBRARY_PATH"] = f"{cudnn_path}:{env.get('LD_LIBRARY_PATH', '')}"
            env["CUDNN_CONFIGURED"] = "1"
            print(f"🔄 Restarting with cuDNN library path: {cudnn_path}")
            os.execve(sys.executable, [sys.executable] + sys.argv, env)
    except (ImportError, AttributeError):
        pass

import pandas as pd
import torch
from faster_whisper import WhisperModel

from cli_utils import (
    add_common_io_arguments,
    configure_hf_cache,
    first_env,
    path_argument,
)


def transcribe_audio_files(
    *,
    audio_dir: Path,
    output_dir: Path,
    evaluation_id: str,
    model_id: str,
    hf_cache: Optional[Path],
    skip_prefix: str,
    beam_size: int,
):
    print(f"🚀 Initializing faster-whisper model: {model_id}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "float32"
    print(f"Using device={device} compute_type={compute_type}")

    cache_dir = configure_hf_cache(hf_cache)
    if cache_dir:
        print(f"Hugging Face cache directory: {cache_dir}")

    try:
        model = WhisperModel(model_id, device=device, compute_type=compute_type)
    except Exception as exc:  # noqa: BLE001
        print(f"Error loading model {model_id}: {exc}")
        return

    supported_extensions = {".wav", ".mp3", ".flac", ".ogg"}
    audio_files = [
        f
        for f in audio_dir.rglob("*")
        if f.is_file()
        and f.suffix.lower() in supported_extensions
        and not (skip_prefix and f.name.startswith(skip_prefix))
    ]

    if not audio_files:
        print(f"🚫 No audio files found in '{audio_dir}' (skip prefix={skip_prefix!r}).")
        return

    print(f"🎧 Found {len(audio_files)} audio file(s). Starting transcription...")

    results = []
    for index, file_path in enumerate(audio_files, 1):
        print(f"[{index}/{len(audio_files)}] Processing {file_path.name}")
        try:
            segments, info = model.transcribe(
                str(file_path),
                task="transcribe",
                beam_size=beam_size,
            )

            for segment in segments:
                results.append(
                    {
                        "AudioFileName": file_path.name,
                        "Start TS": round(segment.start, 2),
                        "End TS": round(segment.end, 2),
                        "Transcript": segment.text.strip(),
                    }
                )

        except Exception as exc:  # noqa: BLE001
            print(f"  Error processing {file_path.name}: {exc}")
            continue

    if not results:
        print("🤷 No text could be transcribed.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"ASR-{evaluation_id}.csv"
    pd.DataFrame(results).to_csv(output_path, index=False, encoding="utf-8")
    print(f"\n🎉 Complete! Results saved to: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automatic speech recognition with faster-whisper")
    add_common_io_arguments(
        parser,
        defaults={
            "audio_dir": "ps6_04",
            "output_dir": "output",
            "evaluation_id": "04",
        },
        audio_env=("ASR_AUDIO_DIR", "PIPELINE_AUDIO_DIR", "AUDIO_DIR"),
        output_env=("ASR_OUTPUT_DIR", "OUTPUT_DIR"),
        eval_env=("ASR_EVALUATION_ID", "PIPELINE_EVALUATION_ID", "EVALUATION_ID"),
    )

    model_default = first_env(("ASR_MODEL_ID", "WHISPER_MODEL_ID"), default="large-v3")
    hf_cache_default = first_env(("ASR_HF_CACHE", "HF_HOME", "HUGGINGFACE_HUB_CACHE"))
    skip_default = first_env(("ASR_SKIP_PREFIX", "PIPELINE_SKIP_PREFIX"), default="ID") or ""
    beam_env = first_env(("ASR_BEAM_SIZE", "PIPELINE_BEAM_SIZE"))
    try:
        beam_default = int(beam_env) if beam_env is not None else 5
    except ValueError:
        beam_default = 5

    parser.add_argument("--model-id", default=model_default, help="Whisper model identifier or local path")
    parser.add_argument(
        "--hf-cache",
        type=path_argument,
        default=path_argument(hf_cache_default) if hf_cache_default else None,
        help="Optional Hugging Face cache directory",
    )
    parser.add_argument(
        "--skip-prefix",
        default=skip_default,
        help="Skip audio files whose filename starts with this prefix",
    )
    parser.add_argument("--beam-size", type=int, default=beam_default, help="Beam size for decoding")

    args = parser.parse_args()

    if args.audio_dir is None or not Path(args.audio_dir).exists():
        raise FileNotFoundError(f"Audio directory not found: {args.audio_dir}")
    if args.output_dir is None:
        raise ValueError("--output-dir must be provided")
    if not args.evaluation_id:
        raise ValueError("--evaluation-id must be provided")

    return args


if __name__ == "__main__":
    parsed = parse_args()
    transcribe_audio_files(
        audio_dir=Path(parsed.audio_dir),
        output_dir=Path(parsed.output_dir),
        evaluation_id=parsed.evaluation_id,
        model_id=parsed.model_id,
        hf_cache=parsed.hf_cache,
        skip_prefix=parsed.skip_prefix,
        beam_size=parsed.beam_size,
    )