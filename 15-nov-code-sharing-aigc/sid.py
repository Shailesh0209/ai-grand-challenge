#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torchaudio

from cli_utils import add_common_io_arguments, expand_path, first_env, path_argument
from pyannote_utils import build_diarization_pipeline, build_embedding_inference

def get_audio_duration(audio_path: Path) -> float:
    info = torchaudio.info(str(audio_path))
    return info.num_frames / info.sample_rate


def extract_enrollment_embedding(
    enrollment_path: Path,
    diarization_pipeline,
    embedding_inference,
    *,
    max_segments: int,
    min_segment_duration: float,
) -> np.ndarray:
    from pyannote.audio import Audio
    from pyannote.core import Segment

    audio_duration = get_audio_duration(enrollment_path)
    print(f"  Audio duration: {audio_duration:.3f} seconds")

    diarization = diarization_pipeline(str(enrollment_path))
    audio = Audio(sample_rate=16000, mono=True)

    embeddings: List[np.ndarray] = []
    for segment, _, _ in diarization.itertracks(yield_label=True):
        clipped_start = max(0.0, segment.start)
        clipped_end = min(audio_duration - 0.01, segment.end)
        if (clipped_end - clipped_start) < min_segment_duration:
            continue

        clipped_segment = Segment(clipped_start, clipped_end)
        try:
            waveform, sample_rate = audio.crop(str(enrollment_path), clipped_segment)
            emb = embedding_inference({"waveform": waveform, "sample_rate": sample_rate})
            embeddings.append(emb)
            print(f"  Extracted segment {len(embeddings)}: {clipped_start:.3f}s - {clipped_end:.3f}s")
            if len(embeddings) >= max_segments:
                break
        except Exception as exc:  # noqa: BLE001
            print(f"  Warning: Skipping segment {clipped_start:.3f}-{clipped_end:.3f}: {exc}")
            continue

    if not embeddings:
        raise ValueError("No valid speech segments found in enrollment audio")

    enrollment_embedding = np.mean(embeddings, axis=0, keepdims=True)
    enrollment_embedding = enrollment_embedding / np.linalg.norm(enrollment_embedding)
    return enrollment_embedding


def extract_segment_embedding(
    audio_path: Path,
    start_time: float,
    end_time: float,
    *,
    embedding_inference,
    min_segment_duration: float,
) -> Optional[np.ndarray]:
    from pyannote.audio import Audio
    from pyannote.core import Segment

    audio_duration = get_audio_duration(audio_path)
    clipped_start = max(0.0, start_time)
    clipped_end = min(audio_duration - 0.01, end_time)
    if (clipped_end - clipped_start) < min_segment_duration:
        return None

    audio = Audio(sample_rate=16000, mono=True)
    segment = Segment(clipped_start, clipped_end)

    try:
        waveform, sample_rate = audio.crop(str(audio_path), segment)
        embedding = embedding_inference({"waveform": waveform, "sample_rate": sample_rate})
        embedding = embedding / np.linalg.norm(embedding)
        return embedding.reshape(1, -1)
    except Exception as exc:  # noqa: BLE001
        print(f"Error extracting segment {clipped_start:.3f}-{clipped_end:.3f}: {exc}")
        return None


def speaker_identification(
    *,
    audio_dir: Path,
    output_dir: Path,
    evaluation_id: str,
    cache_dir: Path,
    segmentation_model_id: str,
    embedding_model_id: str,
    enrollment_prefix: str,
    skip_prefix: str,
    similarity_threshold: float,
    max_enrollment_segments: int,
    min_segment_duration: float,
    cluster_threshold: float,
    min_cluster_size: int,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    diarization_pipeline = build_diarization_pipeline(
        cache_dir=cache_dir,
        segmentation_model_id=segmentation_model_id,
        embedding_model_id=embedding_model_id,
        cluster_threshold=cluster_threshold,
        min_cluster_size=min_cluster_size,
    )
    embedding_inference = build_embedding_inference(
        cache_dir=cache_dir,
        embedding_model_id=embedding_model_id,
        device=device,
    )

    enrollment_files = [
        f for f in audio_dir.rglob("*")
        if f.is_file()
        and f.suffix.lower() in ['.wav', '.mp3', '.flac', '.m4a', '.ogg']
        and f.name.startswith(enrollment_prefix)
    ]

    print(f"Found {len(enrollment_files)} enrollment files\n")
    if not enrollment_files:
        raise FileNotFoundError("No enrollment files found; ensure filenames start with the enrollment prefix")

    enrollment_data: Dict[str, np.ndarray] = {}
    for idx, enrollment_file in enumerate(enrollment_files, 1):
        print(f"[{idx}/{len(enrollment_files)}] Processing enrollment: {enrollment_file.name}")
        try:
            enrollment_embedding = extract_enrollment_embedding(
                enrollment_file,
                diarization_pipeline,
                embedding_inference,
                max_segments=max_enrollment_segments,
                min_segment_duration=min_segment_duration,
            )
            enrollment_id = enrollment_file.stem
            enrollment_data[enrollment_id] = enrollment_embedding
            print("✓ Enrollment embedding extracted successfully\n")
        except Exception as exc:  # noqa: BLE001
            print(f"✗ Error with enrollment {enrollment_file.name}: {exc}\n")
            continue

    if not enrollment_data:
        raise RuntimeError("No valid enrollment embeddings extracted")

    print(f"Successfully enrolled {len(enrollment_data)} speakers: {list(enrollment_data.keys())}\n")
    print("=" * 60)

    audio_files = [
        f for f in audio_dir.rglob("*")
        if f.is_file()
        and f.suffix.lower() in ['.wav', '.mp3', '.flac', '.m4a', '.ogg']
        and not (skip_prefix and f.name.startswith(skip_prefix))
    ]
    print(f"\nFound {len(audio_files)} audio files to evaluate\n")

    all_output_data = [["AudioFileName", "Speaker", "Confidence", "StartTS", "EndTS"]]

    for idx, audio_file in enumerate(audio_files, 1):
        print(f"[{idx}/{len(audio_files)}] Processing: {audio_file.name}")

        try:
            audio_duration = get_audio_duration(audio_file)
            diarization = diarization_pipeline(str(audio_file))

            segments_data = []
            for turn, _, _ in diarization.itertracks(yield_label=True):
                clipped_start = max(0.0, turn.start)
                clipped_end = min(audio_duration - 0.01, turn.end)
                segment_embedding = extract_segment_embedding(
                    audio_file,
                    clipped_start,
                    clipped_end,
                    embedding_inference=embedding_inference,
                    min_segment_duration=min_segment_duration,
                )
                if segment_embedding is not None:
                    segments_data.append({
                        "start": clipped_start,
                        "end": clipped_end,
                        "embedding": segment_embedding,
                    })

            for enrollment_id, enrollment_embedding in enrollment_data.items():
                matches_in_file = 0
                for segment_data in segments_data:
                    similarity = float(np.dot(enrollment_embedding, segment_data['embedding'].T)[0, 0])
                    if similarity >= similarity_threshold:
                        confidence = int(similarity * 100)
                        all_output_data.append([
                            audio_file.name,
                            enrollment_id,
                            confidence,
                            f"{segment_data['start']:.3f}",
                            f"{segment_data['end']:.3f}",
                        ])
                        matches_in_file += 1
                if matches_in_file > 0:
                    print(f"  ✓ {enrollment_id}: {matches_in_file} matches found")

            print()
        except Exception as exc:  # noqa: BLE001
            print(f"  Error: {exc}\n")
            continue

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"SID_{evaluation_id}.csv"
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(all_output_data)

    print("=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    num_matches = len(all_output_data) - 1
    print(f"{evaluation_id}: {num_matches} matching segments → {output_file}")
    print("=" * 60)
    print(f"\nThreshold used: {similarity_threshold}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Speaker identification using cached pyannote models")
    add_common_io_arguments(
        parser,
        defaults={
            "audio_dir": "ps6_04",
            "output_dir": "output",
            "evaluation_id": "04",
        },
        audio_env=("SID_AUDIO_DIR", "PIPELINE_AUDIO_DIR", "AUDIO_DIR"),
        output_env=("SID_OUTPUT_DIR", "OUTPUT_DIR"),
        eval_env=("SID_EVALUATION_ID", "PIPELINE_EVALUATION_ID", "EVALUATION_ID"),
    )

    cache_default = first_env(("SID_PYANNOTE_CACHE", "PYANNOTE_CACHE"))
    parser.add_argument(
        "--pyannote-cache",
        type=path_argument,
        default=path_argument(cache_default) if cache_default else expand_path("~/.cache/torch/pyannote"),
        help="Directory containing cached pyannote models",
    )
    parser.add_argument(
        "--segmentation-model",
        default=first_env(("SID_SEGMENTATION_MODEL",), default="pyannote/segmentation-3.0"),
        help="Segmentation model identifier",
    )
    parser.add_argument(
        "--embedding-model",
        default=first_env(("SID_EMBEDDING_MODEL",), default="pyannote/wespeaker-voxceleb-resnet34-LM"),
        help="Embedding model identifier",
    )
    parser.add_argument(
        "--enrollment-prefix",
        default=first_env(("SID_ENROLLMENT_PREFIX",), default="ID"),
        help="Filename prefix for enrollment audio",
    )
    parser.add_argument(
        "--skip-prefix",
        default=first_env(("SID_SKIP_PREFIX", "SD_SKIP_PREFIX"), default="ID"),
        help="Skip evaluation files that start with this prefix",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=float(first_env(("SID_SIMILARITY_THRESHOLD",), default="0.80")),
        help="Cosine similarity threshold for speaker matches",
    )
    parser.add_argument(
        "--max-enrollment-segments",
        type=int,
        default=int(first_env(("SID_MAX_ENROLLMENT_SEGMENTS",), default="5")),
        help="Maximum speech segments to average per enrollment speaker",
    )
    parser.add_argument(
        "--min-segment-duration",
        type=float,
        default=float(first_env(("SID_MIN_SEGMENT_DURATION",), default="1.0")),
        help="Minimum segment duration (seconds) considered for embeddings",
    )
    parser.add_argument(
        "--cluster-threshold",
        type=float,
        default=float(first_env(("SID_CLUSTER_THRESHOLD",), default="0.7045654963945799")),
        help="Agglomerative clustering threshold",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=int(first_env(("SID_MIN_CLUSTER_SIZE",), default="12")),
        help="Minimum number of frames per cluster",
    )

    args = parser.parse_args()

    if args.audio_dir is None or not Path(args.audio_dir).exists():
        raise FileNotFoundError(f"Audio directory not found: {args.audio_dir}")
    if args.output_dir is None:
        raise ValueError("--output-dir must be provided")
    if not args.evaluation_id:
        raise ValueError("--evaluation-id must be provided")

    speaker_identification(
        audio_dir=args.audio_dir,
        output_dir=args.output_dir,
        evaluation_id=args.evaluation_id,
        cache_dir=args.pyannote_cache,
        segmentation_model_id=args.segmentation_model,
        embedding_model_id=args.embedding_model,
        enrollment_prefix=args.enrollment_prefix,
        skip_prefix=args.skip_prefix,
        similarity_threshold=args.similarity_threshold,
        max_enrollment_segments=args.max_enrollment_segments,
        min_segment_duration=args.min_segment_duration,
        cluster_threshold=args.cluster_threshold,
        min_cluster_size=args.min_cluster_size,
    )
