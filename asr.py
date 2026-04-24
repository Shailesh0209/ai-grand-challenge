import os
import sys

# Check if we need to restart with correct LD_LIBRARY_PATH
if 'CUDNN_CONFIGURED' not in os.environ:
    try:
        import nvidia.cudnn
        cudnn_path = os.path.join(nvidia.cudnn.__path__[0], 'lib')
        if os.path.exists(cudnn_path):
            # Set environment and restart
            env = os.environ.copy()
            env['LD_LIBRARY_PATH'] = f"{cudnn_path}:{env.get('LD_LIBRARY_PATH', '')}"
            env['CUDNN_CONFIGURED'] = '1'
            print(f"🔄 Restarting with cuDNN library path: {cudnn_path}")
            os.execve(sys.executable, [sys.executable] + sys.argv, env)
    except (ImportError, AttributeError):
        pass

# Now safe to import torch and other libraries
import torch
import pandas as pd
from faster_whisper import WhisperModel
from pathlib import Path

def transcribe_audio_files(input_dir: str, output_dir: str, evaluation_id: str):
    """
    Transcribes audio files using faster-whisper large-v3.
    It performs language identification for each file and then
    transcribes it, saving all segments.
    """
    print("🚀 Initializing faster-whisper large-v3...")

    # 1. Check for GPU and set compute type
    if torch.cuda.is_available():
        device = "cuda"
        compute_type = "float16"
        print("✅ GPU detected. Using CUDA with float16.")
    else:
        device = "cpu"
        compute_type = "float32"
        print("🖥️ Using CPU with float32.")

    # Explain where the model is taken from and where it will be cached
    # The identifier "large-v3" will make faster-whisper/huggingface download
    # the OpenAI Whisper Large v3 model (openai/whisper-large-v3) and cache it
    # in the Hugging Face cache (HF_HOME or ~/.cache/huggingface). If you have
    # the model downloaded locally, pass the local path instead of "large-v3".
    hf_cache = os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    print(f"Model identifier being used: 'large-v3' (resolved via Hugging Face).")
    print(f"Hugging Face cache directory: {hf_cache}")
    print("If you want to use a locally-downloaded model, pass the local path to WhisperModel instead of 'large-v3'.")

    # 2. Load the model (from your LID code)
    try:
        model = WhisperModel("large-v3", device=device, compute_type=compute_type)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please ensure faster-whisper is installed: pip install faster-whisper")
        return

    # 3. Find audio files (using Path logic from your LID code)
    print(f"🔍 Searching for audio files in: {input_dir}")
    audio_folder = Path(input_dir)
    supported_extensions = ['.wav', '.mp3', '.flac', '.ogg']
    
    # Using the exact file filtering logic you provided
    audio_files = [f for f in audio_folder.rglob("*")
                   if f.is_file()
                   and f.suffix.lower() in supported_extensions
                   and not f.name.startswith("ID")]

    if not audio_files:
        print(f"🚫 No audio files found in '{input_dir}' (excluding ID* files).")
        return

    print(f"🎧 Found {len(audio_files)} audio file(s). Starting transcription...")

    # 4. Transcribe files and collect results
    results = []
    for i, file_path in enumerate(audio_files):
        filename = file_path.name
        print(f"Processing [{i+1}/{len(audio_files)}]: {filename}")
        
        try:
            # This single call performs LID and returns all segments
            # We add task="transcribe" to prevent automatic translation
            segments, info = model.transcribe(str(file_path), task="transcribe")
            
            detected_language = info.language
            lang_prob = info.language_probability

            # Collect each transcribed segment
            for segment in segments:
                results.append({
                    "AudioFileName": filename,
                    # "Language": detected_language.capitalize(),
                    # "LanguageProbability": round(lang_prob * 100, 2),
                    "Start TS": round(segment.start, 2),
                    "End TS": round(segment.end, 2),
                    "Transcript": segment.text.strip()
                })
        
        except Exception as e:
            print(f" Error processing {filename}: {e}")
            continue

    if not results:
        print("🤷 No text could be transcribed.")
        return

    # 5. Save to CSV
    df = pd.DataFrame(results)
    
    # Ensure columns are in a logical order
    df = df[[
        "AudioFileName", 
        "Start TS", 
        "End TS", 
        "Transcript"
    ]]
    
    os.makedirs(output_dir, exist_ok=True)
    asr_path = os.path.join(output_dir, f"ASR-{evaluation_id}.csv")
    df.to_csv(asr_path, index=False, encoding='utf-8')
    print(f"\n🎉 Complete! Results saved to: {asr_path}")
    
    # Exit cleanly after completion
    sys.exit(0)

if __name__ == '__main__':
    INPUT_AUDIO_DIR = "/home/shailx/31-oct-submission/ps6_04"  #should change the path as required
    OUTPUT_CSV_DIR = "/home/shailx/31-oct-submission/25-oct-output" #should change the path as required
    EVALUATION_ID = "04" #should change the id as required

    transcribe_audio_files(
        input_dir=INPUT_AUDIO_DIR,
        output_dir=OUTPUT_CSV_DIR,
        evaluation_id=EVALUATION_ID
    )