from omegaconf import OmegaConf
from pyannote.audio.pipelines import SpeakerDiarization
import torch
import torchaudio
import csv
from pathlib import Path
import os

# ==================================================
# ✅ 1. Local model paths
# ==================================================
MODEL_PATH = "/home/shailx/.cache/torch/pyannote/models--pyannote--speaker-diarization-3.1/snapshots/84fd25912480287da0247647c3d2b4853cb3ee5d"
EMBEDDING_MODEL = "/home/shailx/.cache/torch/pyannote/models--pyannote--wespeaker-voxceleb-resnet34-LM/snapshots/837717ddb9ff5507820346191109dc79c958d614"
SEGMENTATION_MODEL = "/home/shailx/.cache/torch/pyannote/models--pyannote--segmentation-3.0/snapshots/e66f3d3b9eb0873085418a7b813d3b369bf160bb"

# ==================================================
# ✅ 2. Initialize pipeline
# ==================================================
print("Loading speaker diarization pipeline configuration...")
config_path = os.path.join(MODEL_PATH, "config.yaml")
config = OmegaConf.load(config_path)

print("Initializing speaker diarization pipeline...")
pipeline = SpeakerDiarization.from_pretrained(MODEL_PATH)

# ==================================================
# ✅ 3. Load segmentation & embedding models
# ==================================================
print("Loading segmentation model weights...")
seg_checkpoint = os.path.join(SEGMENTATION_MODEL, "pytorch_model.bin")
segmentation_state_dict = torch.load(seg_checkpoint, map_location="cpu")

print("Loading embedding model weights...")
emb_checkpoint = os.path.join(EMBEDDING_MODEL, "pytorch_model.bin")
embedding_state_dict = torch.load(emb_checkpoint, map_location="cpu")

# Replace pretrained submodules
pipeline.segmentation.model.load_state_dict(segmentation_state_dict)
pipeline.embedding.model.load_state_dict(embedding_state_dict)

# ==================================================
# ✅ 4. Move to GPU if available
# ==================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pipeline.to(device)
print(f"Pipeline loaded on device: {device}")

# ==================================================
# ✅ 5. Input / Output setup
# ==================================================
audio_folder = "ps6_04"
evaluation_id = "04"

audio_files = [
    f for f in Path(audio_folder).rglob("*")
    if f.is_file()
    and f.suffix.lower() in [".wav", ".mp3", ".flac", ".m4a", ".ogg"]
    and not f.name.startswith("ID")
]

print(f"Found {len(audio_files)} audio files.")
output_data = [["AudioFileName", "Speaker", "Confidence", "StartTS", "EndTS"]]

# ==================================================
# ✅ 6. Process audio files
# ==================================================
for idx, audio_file in enumerate(audio_files, 1):
    print(f"[{idx}/{len(audio_files)}] Processing: {audio_file.name}")
    try:
        waveform, sample_rate = torchaudio.load(str(audio_file))

        diarization = pipeline({"waveform": waveform, "sample_rate": sample_rate})

        for turn, _, speaker in diarization.itertracks(yield_label=True):
            output_data.append([
                audio_file.name,
                speaker.replace("SPEAKER_", "Speaker"),
                100,  # confidence placeholder
                f"{turn.start:.3f}",
                f"{turn.end:.3f}"
            ])

        n_segments = len([s for s in output_data if s[0] == audio_file.name])
        print(f"  Found {n_segments} segments")

    except Exception as e:
        print(f"  Error processing {audio_file.name}: {e}")
        import traceback
        traceback.print_exc()
        continue

# ==================================================
# ✅ 7. Write output CSV
# ==================================================
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)
output_file = os.path.join(output_dir, f"SD_{evaluation_id}.csv")

with open(output_file, "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows(output_data)

print(f"\n✅ Complete! {len(output_data) - 1} segments written to {output_file}")