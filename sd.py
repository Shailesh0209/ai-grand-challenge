#!/usr/bin/env python3
import os
import warnings
import torch
from pathlib import Path
import csv
from pyannote.audio.pipelines.speaker_diarization import SpeakerDiarization
from pyannote.audio import Model

# Optional: reduce warnings clutter
warnings.filterwarnings("ignore")

# -------------------------------------------------------------
# 1️⃣ Load segmentation and embedding models from local cache
# -------------------------------------------------------------
cache_base = Path.home() / ".cache/torch/pyannote"

seg_dir = cache_base / "models--pyannote--segmentation-3.0" / "snapshots"
emb_dir = cache_base / "models--pyannote--wespeaker-voxceleb-resnet34-LM" / "snapshots"

# Pick the first available snapshot folder (since there’s usually one)
seg_snapshot = sorted(seg_dir.glob("*"))[0]
emb_snapshot = sorted(emb_dir.glob("*"))[0]

print(f"Using segmentation model from: {seg_snapshot}")
print(f"Using embedding model from: {emb_snapshot}")
print("Loading models...")

# segmentation_model = Model.from_pretrained(str(seg_snapshot))
# embedding_model = Model.from_pretrained(str(emb_snapshot))

segmentation_model = Model.from_pretrained(
    "pyannote/segmentation-3.0",
    use_auth_token=False,
    local_files_only=True
)

embedding_model = Model.from_pretrained(
    "pyannote/wespeaker-voxceleb-resnet34-LM",
    use_auth_token=False,
    local_files_only=True
)


# -------------------------------------------------------------
# 2️⃣ Build the diarization pipeline OFFLINE (no token)
# -------------------------------------------------------------
pipeline = SpeakerDiarization(
    segmentation=segmentation_model,
    embedding=embedding_model,
    clustering="AgglomerativeClustering"
)

# -------------------------------------------------------------
# 3️⃣ Instantiate with parameters from your downloaded snapshot
# -------------------------------------------------------------
pipeline.instantiate({
    "clustering": {
        "method": "centroid",
        "min_cluster_size": 12,
        "threshold": 0.7045654963945799
    },
    "segmentation": {
        "min_duration_off": 0.0
    }
})

# -------------------------------------------------------------
# 4️⃣ Send to GPU (if available)
# -------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pipeline.to(device)

# -------------------------------------------------------------
# 5️⃣ Process your audio folder
# -------------------------------------------------------------
audio_folder = "ps6_nitish"  # update if needed
audio_files = sorted([
    f for f in Path(audio_folder).rglob("*")
    if f.is_file()
    and f.suffix.lower() in [".wav", ".mp3", ".flac", ".m4a", ".ogg"]
    and not f.name.startswith("ID")
])

print(f"Found {len(audio_files)} files\n")

# -------------------------------------------------------------
# 6️⃣ Run diarization and write output
# -------------------------------------------------------------
output_data = [["AudioFileName", "Speaker", "StartTS", "EndTS", "Duration"]]

for idx, audio_file in enumerate(audio_files, 1):
    print(f"[{idx}/{len(audio_files)}] {audio_file.name}")
    diarization = pipeline(str(audio_file))

    for turn, _, speaker in diarization.itertracks(yield_label=True):
        output_data.append([
            audio_file.name,
            speaker.replace("SPEAKER_", "Speaker"),
            f"{turn.start:.3f}",
            f"{turn.end:.3f}",
            f"{turn.duration:.3f}"
        ])

# Save results
output_csv = "SD_04.csv"
with open(output_csv, "w", newline="") as f:
    csv.writer(f).writerows(output_data)

print(f"\n✅ Done! {len(output_data) - 1} segments saved to {output_csv}")
