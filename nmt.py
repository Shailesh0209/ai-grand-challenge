from faster_whisper import WhisperModel
import csv
from pathlib import Path

# Initialize model
model = WhisperModel("large-v3", device="cuda", compute_type="float16")

# Input audio folder and evaluation ID
audio_folder = "ps6_04"  # Change this to your audio folder
evaluation_id = "04"  # Change this for each run

# Get all audio files and filter out files starting with "ID"
audio_files = [f 
               for f in Path(audio_folder).rglob("*") 
               if f.is_file() 
               and f.suffix.lower() in ['.wav', '.mp3', '.flac', '.ogg']
               and not f.name.startswith("ID")]

print(f"Found {len(audio_files)} audio files to process")

# Prepare output
output_data = [["AudioFileName", "Start TS", "End TS", "Translation"]]

# Process each audio file
for idx, audio_file in enumerate(audio_files, 1):
    print(f"[{idx}/{len(audio_files)}] Processing: {audio_file.name}")
    
    try:
        # Transcribe with translation to English
        segments, info = model.transcribe(
            str(audio_file),
            task="translate",  # This translates to English
            beam_size=5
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
output_dir = Path("31-oct-output")
output_dir.mkdir(exist_ok=True)
output_file = output_dir / f"NMT_{evaluation_id}.csv"
# Save to CSV
with open(output_file, 'w', newline='', encoding='utf-8') as f:
    csv.writer(f).writerows(output_data)

print(f"\nComplete! {len(output_data) - 1} segments written to {output_file}")