#!/usr/bin/env python3
"""
Quick test script to verify Parakeet installation and functionality
Run this WITHOUT Docker to test if everything works
"""

import sys
import os

def check_dependencies():
    """Check if all required dependencies are installed"""
    print("Checking dependencies...")
    print("=" * 80)

    missing_deps = []

    # Check Python version
    python_version = sys.version_info
    print(f"[OK] Python version: {python_version.major}.{python_version.minor}.{python_version.micro}")

    if python_version < (3, 8):
        print("[ERROR] Python 3.8+ required")
        return False

    # Check PyTorch
    try:
        import torch
        print(f"[OK] PyTorch version: {torch.__version__}")

        # Check CUDA availability
        if torch.cuda.is_available():
            print(f"[OK] CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"     CUDA version: {torch.version.cuda}")
        else:
            print("[WARN] CUDA not available - will use CPU (slower)")
    except ImportError:
        print("[ERROR] PyTorch not installed")
        missing_deps.append("torch")

    # Check NeMo
    try:
        import nemo
        import nemo.collections.asr as nemo_asr
        print(f"[OK] NeMo installed")
    except ImportError:
        print("[ERROR] NeMo not installed")
        missing_deps.append("nemo_toolkit[asr]")

    # Check audio libraries
    try:
        import soundfile
        print(f"[OK] soundfile installed")
    except ImportError:
        print("[ERROR] soundfile not installed")
        missing_deps.append("soundfile")

    try:
        import librosa
        print(f"[OK] librosa installed")
    except ImportError:
        print("[WARN] librosa not installed (optional)")

    print("=" * 80)

    if missing_deps:
        print("\n[ERROR] Missing dependencies:")
        for dep in missing_deps:
            print(f"  - {dep}")
        print("\nInstall them with:")
        print(f"  pip install {' '.join(missing_deps)}")
        return False

    print("\n[SUCCESS] All core dependencies installed!\n")
    return True


def download_sample_audio():
    """Download a sample audio file for testing"""
    print("Preparing sample audio...")
    print("=" * 80)

    # Create audio directory if it doesn't exist
    audio_dir = "audio"
    if not os.path.exists(audio_dir):
        os.makedirs(audio_dir)
        print(f"[OK] Created {audio_dir}/ directory")

    # We'll create a simple text-to-speech audio or download one
    print("\n[INFO] To test this, you need an audio file.")
    print(f"       Place a .wav file in the '{audio_dir}/' directory")
    print("       Or download a sample from: https://www2.cs.uic.edu/~i101/SoundFiles/")
    print("\nFor now, let's try to download a sample...")

    try:
        import urllib.request
        sample_url = "https://www2.cs.uic.edu/~i101/SoundFiles/preamble10.wav"
        sample_file = os.path.join(audio_dir, "sample.wav")

        if not os.path.exists(sample_file):
            print(f"\nDownloading sample audio from {sample_url}...")
            urllib.request.urlretrieve(sample_url, sample_file)
            print(f"[OK] Downloaded to {sample_file}")
            return sample_file
        else:
            print(f"[OK] Sample audio already exists: {sample_file}")
            return sample_file

    except Exception as e:
        print(f"[WARN] Could not download sample audio: {e}")
        print(f"       Please manually place a .wav file in '{audio_dir}/' directory")
        return None


def test_model_loading():
    """Test loading the Parakeet model"""
    print("\nTesting Parakeet model loading...")
    print("=" * 80)

    try:
        import nemo.collections.asr as nemo_asr
        import time

        print("Loading Parakeet model (this may take a few minutes)...")
        print("Model: nvidia/parakeet-tdt-0.6b-v3")

        start_time = time.time()
        model = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v3")
        load_time = time.time() - start_time

        print(f"[OK] Model loaded successfully in {load_time:.2f} seconds")

        return model

    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return None


def test_transcription(model, audio_file):
    """Test transcription on a sample audio file"""
    print("\nTesting transcription...")
    print("=" * 80)

    if not audio_file or not os.path.exists(audio_file):
        print("[ERROR] No audio file available for testing")
        return

    try:
        import time

        print(f"Transcribing: {audio_file}")
        start_time = time.time()

        result = model.transcribe([audio_file])
        transcription_time = time.time() - start_time

        text = result[0].text

        print(f"[OK] Transcription completed in {transcription_time:.2f} seconds")
        print("\n" + "=" * 80)
        print("TRANSCRIPTION RESULT:")
        print("=" * 80)
        print(text)
        print("=" * 80)

    except Exception as e:
        print(f"[ERROR] Transcription failed: {e}")


def main():
    print("\n" + "=" * 80)
    print("PARAKEET SPEECH-TO-TEXT - QUICK TEST")
    print("=" * 80 + "\n")

    # Step 1: Check dependencies
    if not check_dependencies():
        print("\nPlease install missing dependencies first")
        print("\nQuick install command:")
        print("  pip install torch torchaudio nemo_toolkit[asr] soundfile")
        sys.exit(1)

    # Step 2: Download sample audio
    audio_file = download_sample_audio()

    # Step 3: Load model
    model = test_model_loading()
    if not model:
        print("\nModel loading failed")
        sys.exit(1)

    # Step 4: Test transcription
    if audio_file:
        test_transcription(model, audio_file)
    else:
        print("\nSkipping transcription test (no audio file)")

    print("\n" + "=" * 80)
    print("TEST COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("\nNext steps:")
    print("  1. Try the full scripts in the scripts/ directory")
    print("  2. Use your own audio files")
    print("  3. Build and run the Docker container for deployment")
    print()


if __name__ == "__main__":
    main()
