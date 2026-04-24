from pyannote.audio import Model, Inference
from pyannote.audio.pipelines.speaker_diarization import SpeakerDiarization
import torch
import torchaudio
import csv
from pathlib import Path
import numpy as np
import os

# Initialize models
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------------------------------------------
# Load segmentation & embedding models from local cache only
# -------------------------------------------------------------
cache_base = Path.home() / ".cache/torch/pyannote"
seg_dir = cache_base / "models--pyannote--segmentation-3.0" / "snapshots"
emb_dir = cache_base / "models--pyannote--wespeaker-voxceleb-resnet34-LM" / "snapshots"

seg_snapshots = sorted(seg_dir.glob("*"))
emb_snapshots = sorted(emb_dir.glob("*"))

if not seg_snapshots:
    raise FileNotFoundError("No local segmentation model snapshots found. Download them once with HF token, then rerun.")
if not emb_snapshots:
    raise FileNotFoundError("No local embedding model snapshots found. Download them once with HF token, then rerun.")

seg_snapshot = seg_snapshots[0]
emb_snapshot = emb_snapshots[0]

print(f"Using segmentation model from: {seg_snapshot}")
print(f"Using embedding model from: {emb_snapshot}")
print("Loading models...")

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


# Build diarization pipeline without HF token
diarization_pipeline = SpeakerDiarization(
    segmentation=segmentation_model,
    embedding=embedding_model,
    clustering="AgglomerativeClustering"
)

diarization_pipeline.instantiate({
    "clustering": {
        "method": "centroid",
        "min_cluster_size": 12,
        "threshold": 0.7045654963945799
    },
    "segmentation": {
        "min_duration_off": 0.0
    }
})

diarization_pipeline.to(device)


# Prepare embedding inference using local model only
embedding_inference = Inference(
    Model.from_pretrained(
        "pyannote/wespeaker-voxceleb-resnet34-LM",
        use_auth_token=False,
        local_files_only=True
    ),
    window="whole",
    device=device
)


def get_audio_duration(audio_path):
    """Get the actual duration of the audio file"""
    info = torchaudio.info(audio_path)
    duration = info.num_frames / info.sample_rate
    return duration


def extract_enrollment_embedding(audio_path):
    """Extract speaker embedding from enrollment audio with boundary checking"""
    from pyannote.audio import Audio
    from pyannote.core import Segment
    
    # Get actual audio duration
    audio_duration = get_audio_duration(audio_path)
    print(f"  Audio duration: {audio_duration:.3f} seconds")
    
    # Run diarization on enrollment
    diarization = diarization_pipeline(audio_path)
    
    # Get all speech segments
    embeddings = []
    audio = Audio(sample_rate=16000, mono=True)
    
    segment_count = 0
    for segment, _, speaker in diarization.itertracks(yield_label=True):
        # Clip segment to audio bounds
        clipped_start = max(0.0, segment.start)
        clipped_end = min(audio_duration - 0.01, segment.end)  # Leave small margin
        
        # Skip if segment is too short after clipping
        if (clipped_end - clipped_start) < 1.0:
            continue
        
        clipped_segment = Segment(clipped_start, clipped_end)
        
        try:
            # Extract waveform for this segment
            waveform, sample_rate = audio.crop(audio_path, clipped_segment)
            
            # Extract embedding
            emb = embedding_inference({"waveform": waveform, "sample_rate": sample_rate})
            embeddings.append(emb)
            segment_count += 1
            print(f"  Extracted segment {segment_count}: {clipped_start:.3f}s - {clipped_end:.3f}s")
            
            # Use first 5 good segments
            if len(embeddings) >= 5:
                break
        except Exception as e:
            print(f"  Warning: Skipping segment {clipped_start:.3f}-{clipped_end:.3f}: {e}")
            continue
    
    if len(embeddings) == 0:
        raise ValueError("No valid speech segments found in enrollment audio")
    
    print(f"  Using {len(embeddings)} segments for enrollment")
    
    # Average all embeddings from enrollment
    enrollment_embedding = np.mean(embeddings, axis=0, keepdims=True)
    # Normalize
    enrollment_embedding = enrollment_embedding / np.linalg.norm(enrollment_embedding)
    
    return enrollment_embedding


def extract_segment_embedding(audio_path, start_time, end_time):
    """Extract speaker embedding from a specific segment with boundary checking"""
    from pyannote.audio import Audio
    from pyannote.core import Segment
    
    # Get audio duration
    audio_duration = get_audio_duration(audio_path)
    
    # Clip to audio bounds
    clipped_start = max(0.0, start_time)
    clipped_end = min(audio_duration - 0.01, end_time)
    
    # Skip very short segments
    if (clipped_end - clipped_start) < 1.0:
        return None
    
    audio = Audio(sample_rate=16000, mono=True)
    segment = Segment(clipped_start, clipped_end)
    
    try:
        waveform, sample_rate = audio.crop(audio_path, segment)
        
        # Extract embedding
        embedding = embedding_inference({"waveform": waveform, "sample_rate": sample_rate})
        
        # Normalize
        embedding = embedding / np.linalg.norm(embedding)
        
        return embedding.reshape(1, -1)
    except Exception as e:
        print(f"Error extracting segment {clipped_start:.3f}-{clipped_end:.3f}: {e}")
        return None


# Configuration
audio_folder = "ps6_04"
evaluation_id = "04"
enrollment_folder = audio_folder  # Use same folder, or specify different folder
similarity_threshold = 0.80


# Get enrollment files (files starting with "ID")
enrollment_files = [f for f in Path(enrollment_folder).rglob("*") 
                    if f.is_file() 
                    and f.suffix.lower() in ['.wav', '.mp3', '.flac', '.m4a', '.ogg']
                    and f.name.startswith("ID")]

print(f"Found {len(enrollment_files)} enrollment files\n")

if len(enrollment_files) == 0:
    print("Error: No enrollment files found (files should start with 'ID')")
    exit(1)


# Extract embeddings for all enrollment speakers
enrollment_data = {}  # {speaker_id: embedding}

for idx, enrollment_file in enumerate(enrollment_files, 1):
    print(f"[{idx}/{len(enrollment_files)}] Processing enrollment: {enrollment_file.name}")
    try:
        enrollment_embedding = extract_enrollment_embedding(str(enrollment_file))
        enrollment_id = enrollment_file.stem  # e.g., "ID21"
        enrollment_data[enrollment_id] = enrollment_embedding
        print(f"✓ Enrollment embedding extracted successfully\n")
    except Exception as e:
        print(f"✗ Error with enrollment {enrollment_file.name}: {e}")
        import traceback
        traceback.print_exc()
        print()
        continue

if len(enrollment_data) == 0:
    print("Error: No valid enrollment embeddings extracted")
    exit(1)

print(f"Successfully enrolled {len(enrollment_data)} speakers: {list(enrollment_data.keys())}\n")
print("="*60)


# Get audio files to evaluate (excluding files starting with "ID")
audio_files = [f for f in Path(audio_folder).rglob("*") 
               if f.is_file() 
               and f.suffix.lower() in ['.wav', '.mp3', '.flac', '.m4a', '.ogg']
               and not f.name.startswith("ID")]

print(f"\nFound {len(audio_files)} audio files to evaluate\n")


# Prepare output data for each enrollment speaker
# output_data_per_speaker = {speaker_id: [["AudioFileName", "Speaker", "Confidence", "StartTS", "EndTS"]] 
#                            for speaker_id in enrollment_data.keys()}
all_output_data = [["AudioFileName", "Speaker", "Confidence", "StartTS", "EndTS"]]


# Process each audio file
for idx, audio_file in enumerate(audio_files, 1):
    print(f"[{idx}/{len(audio_files)}] Processing: {audio_file.name}")
    
    try:
        # Get audio duration
        audio_duration = get_audio_duration(str(audio_file))
        
        # Run diarization once per file
        diarization = diarization_pipeline(str(audio_file))
        
        # Extract all segment embeddings once
        segments_data = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            # Clip to audio bounds
            clipped_start = max(0.0, turn.start)
            clipped_end = min(audio_duration - 0.01, turn.end)
            
            # Extract embedding for this segment
            segment_embedding = extract_segment_embedding(
                str(audio_file), 
                clipped_start, 
                clipped_end
            )
            
            if segment_embedding is not None:
                segments_data.append({
                    'start': clipped_start,
                    'end': clipped_end,
                    'embedding': segment_embedding
                })
        
        # Match against each enrollment speaker
        for enrollment_id, enrollment_embedding in enrollment_data.items():
            matches_in_file = 0
            
            for segment_data in segments_data:
                # Calculate cosine similarity
                similarity = np.dot(enrollment_embedding, segment_data['embedding'].T)[0, 0]
                
                # If similarity exceeds threshold, this is the enrolled speaker
                if similarity >= similarity_threshold:
                    confidence = int(similarity * 100)
                    all_output_data.append([
                        audio_file.name,
                        enrollment_id,
                        confidence,
                        f"{segment_data['start']:.3f}",
                        f"{segment_data['end']:.3f}"
                    ])
                    matches_in_file += 1
            
            if matches_in_file > 0:
                print(f"  ✓ {enrollment_id}: {matches_in_file} matches found")
        
        print()
    
    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        print()
        continue


# Save separate CSV for each enrollment speaker
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)

print("="*60)
print("RESULTS SUMMARY")
print("="*60)

output_file = output_dir / f"SID_{evaluation_id}.csv"
with open(output_file, 'w', newline='', encoding='utf-8') as f:
    csv.writer(f).writerows(all_output_data)


num_matches = len(all_output_data) - 1  # Subtract header row
print(f"{evaluation_id}: {num_matches} matching segments → {output_file}")

print("="*60)
print(f"\nThreshold used: {similarity_threshold}")
print(f"\nTuning suggestions:")
print(f"  - Too many matches? Increase threshold to 0.85-0.90")
print(f"  - Too few matches? Decrease threshold to 0.75-0.80")
print(f"="*60)
