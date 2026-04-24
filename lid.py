import os
import csv
from pathlib import Path
import torch
from faster_whisper import WhisperModel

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


def language_identification(input_dir: str, output_dir: str, evaluation_id: str):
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

    # Load Whisper model
    try:
        model = WhisperModel("large-v3", device=device, compute_type=compute_type)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Try: pip install faster-whisper")
        return

    # Prepare input folder and filter valid audio files
    audio_folder = Path(input_dir)
    supported_extensions = ['.wav', '.mp3', '.flac', '.ogg']

    audio_files = [
        f for f in audio_folder.rglob("*")
        if f.is_file()
        and f.suffix.lower() in supported_extensions
        and not f.name.startswith("ID")
    ]

    if not audio_files:
        print(f"No valid audio files found in '{input_dir}'.")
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
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"LID_{evaluation_id}.csv")

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(output_data)

    print(f"Completed! {len(output_data) - 1} rows written to: {output_file}")


if __name__ == "__main__":
    # CONFIGURATION

    INPUT_AUDIO_DIR = "/home/shailx/31-oct-submission/ps6_04"  #should change the path as required
    OUTPUT_CSV_DIR = "/home/shailx/31-oct-submission/25-oct-output" #should change the path as required
    EVALUATION_ID = "04" #should change the id as required

    language_identification(
        input_dir=INPUT_AUDIO_DIR,
        output_dir=OUTPUT_CSV_DIR,
        evaluation_id=EVALUATION_ID
    )
