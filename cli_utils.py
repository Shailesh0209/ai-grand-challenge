"""Helpers for consistent CLI/environment handling across audio pipelines."""
import os
from pathlib import Path
from typing import Iterable, Optional, Sequence


def _ensure_iterable(env_keys: Sequence[str]) -> Sequence[str]:
    return env_keys if isinstance(env_keys, (list, tuple)) else tuple(env_keys)


def first_env(env_keys: Iterable[str], default: Optional[str] = None) -> Optional[str]:
    """Return the first non-empty environment variable value from env_keys."""
    for key in _ensure_iterable(tuple(env_keys)):
        value = os.environ.get(key)
        if value:
            return value
    return default


def expand_path(value: Optional[str]) -> Optional[Path]:
    """Expand ~ and environment variables for a path if provided."""
    if value is None:
        return None
    return Path(os.path.expandvars(value)).expanduser()


def path_argument(argument: str) -> Path:
    """argparse helper that expands user/home references on input paths."""
    return expand_path(argument) or Path(argument)


def add_common_io_arguments(
    parser,
    *,
    defaults: Optional[dict] = None,
    audio_env: Sequence[str] = (),
    output_env: Sequence[str] = (),
    eval_env: Sequence[str] = (),
):
    """Attach shared audio/output/evaluation-id options to an ArgumentParser."""
    defaults = defaults or {}

    audio_default = expand_path(first_env(audio_env, defaults.get("audio_dir")))
    output_default = expand_path(first_env(output_env, defaults.get("output_dir")))
    eval_default = first_env(eval_env, defaults.get("evaluation_id"))

    parser.add_argument(
        "--audio-dir",
        type=path_argument,
        default=audio_default,
        help="Directory containing input audio files",
    )
    parser.add_argument(
        "--output-dir",
        type=path_argument,
        default=output_default,
        help="Directory where CSV outputs should be written",
    )
    parser.add_argument(
        "--evaluation-id",
        default=eval_default,
        help="Identifier appended to generated CSV files",
    )
    return parser
