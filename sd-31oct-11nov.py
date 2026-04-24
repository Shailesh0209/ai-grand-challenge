# from pyannote.audio import Pipeline
# import torch
# import csv
# from pathlib import Path

# # Set your Hugging Face token through the environment when downloading models.

# # Initialize pipeline
# pipeline = Pipeline.from_pretrained(
#     "pyannote/speaker-diarization-3.1",
#     use_auth_token=HF_TOKEN
# )

# # Move to GPU
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# pipeline.to(device)

# # Input audio folder and evaluation ID
# audio_folder = "ps6_04"
# evaluation_id = "04"

# # Get audio files (excluding files starting with "ID")
# audio_files = [f for f in Path(audio_folder).rglob("*") 
#                if f.is_file() 
#                and f.suffix.lower() in ['.wav', '.mp3', '.flac', '.m4a', '.ogg']
#                and not f.name.startswith("ID")]

# print(f"Found {len(audio_files)} audio files")

# # Prepare output
# output_data = [["AudioFileName", "Speaker", "Confidence", "StartTS", "EndTS"]]

# # Process each audio file
# for idx, audio_file in enumerate(audio_files, 1):
#     print(f"[{idx}/{len(audio_files)}] Processing: {audio_file.name}")
    
#     try:
#         # Apply diarization
#         diarization = pipeline(str(audio_file))
        
#         # Extract segments
#         for turn, _, speaker in diarization.itertracks(yield_label=True):
#             output_data.append([
#                 audio_file.name,
#                 speaker.replace("SPEAKER_", "Speaker"),  # Format: Speaker0 -> Speaker
#                 100,  # Confidence (pyannote doesn't provide per-segment confidence)
#                 f"{turn.start:.3f}",
#                 f"{turn.end:.3f}"
#             ])
        
#         print(f"  Found {len([s for s in output_data if s[0] == audio_file.name])} segments")
    
#     except Exception as e:
#         print(f"  Error: {e}")
#         import traceback
#         traceback.print_exc()
#         continue

# # Save to CSV
# output_file = f"SD_{evaluation_id}.csv"
# with open(output_file, 'w', newline='', encoding='utf-8') as f:
#     csv.writer(f).writerows(output_data)

# print(f"\nComplete! {len(output_data) - 1} segments written to {output_file}")
