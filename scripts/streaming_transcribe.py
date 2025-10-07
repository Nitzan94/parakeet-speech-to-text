#!/usr/bin/env python3
"""
Real-time streaming speech-to-text using NVIDIA Parakeet model
"""

import os
import sys
import argparse
import time
import queue
import threading
import numpy as np
import soundfile as sf
import nemo.collections.asr as nemo_asr

try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False
    print("WARNING: pyaudio not available. Microphone streaming will not work.")


class StreamingTranscriber:
    """
    Handles real-time streaming transcription
    """

    def __init__(self, model_name="nvidia/parakeet-tdt-0.6b-v3", use_gpu=True):
        """
        Initialize the streaming transcriber

        Args:
            model_name: Model name from Hugging Face or NGC
            use_gpu: Whether to use GPU for inference
        """
        print(f"Loading model: {model_name}")
        self.model = nemo_asr.models.ASRModel.from_pretrained(model_name)

        if use_gpu:
            self.model = self.model.cuda()
        else:
            self.model = self.model.cpu()

        print("Model loaded successfully")

        # Audio parameters
        self.sample_rate = 16000  # Parakeet expects 16kHz audio
        self.chunk_duration = 2.0  # Process audio in 2-second chunks
        self.chunk_size = int(self.sample_rate * self.chunk_duration)

        # Buffer for audio chunks
        self.audio_queue = queue.Queue()
        self.is_recording = False

    def transcribe_chunk(self, audio_chunk, show_timing=False):
        """
        Transcribe a single audio chunk

        Args:
            audio_chunk: Audio data as numpy array
            show_timing: Whether to show timing information

        Returns:
            Transcription text
        """
        start_time = time.time()

        # Save chunk to temporary file (NeMo expects file paths)
        temp_file = "/tmp/temp_audio_chunk.wav"
        sf.write(temp_file, audio_chunk, self.sample_rate)

        # Transcribe
        hypotheses = self.model.transcribe([temp_file])
        text = hypotheses[0].text

        # Clean up
        if os.path.exists(temp_file):
            os.remove(temp_file)

        if show_timing:
            transcription_time = time.time() - start_time
            print(f"[Transcription time: {transcription_time:.3f}s]")

        return text

    def stream_from_file(self, audio_file, show_timing=False):
        """
        Simulate streaming by processing an audio file in chunks

        Args:
            audio_file: Path to audio file
            show_timing: Whether to show timing information
        """
        print(f"\nStreaming transcription from: {audio_file}")
        print("=" * 80)

        # Load audio file
        audio_data, sample_rate = sf.read(audio_file)

        # Resample if necessary
        if sample_rate != self.sample_rate:
            print(f"Resampling from {sample_rate}Hz to {self.sample_rate}Hz")
            from scipy import signal
            num_samples = int(len(audio_data) * self.sample_rate / sample_rate)
            audio_data = signal.resample(audio_data, num_samples)

        # Process in chunks
        num_chunks = len(audio_data) // self.chunk_size + 1
        print(f"Processing {num_chunks} chunks of {self.chunk_duration}s each\n")

        full_transcription = []

        for i in range(num_chunks):
            start_idx = i * self.chunk_size
            end_idx = min((i + 1) * self.chunk_size, len(audio_data))

            chunk = audio_data[start_idx:end_idx]

            if len(chunk) < self.sample_rate * 0.5:  # Skip chunks shorter than 0.5s
                continue

            print(f"[Chunk {i+1}/{num_chunks}] ", end="", flush=True)
            text = self.transcribe_chunk(chunk, show_timing=show_timing)

            if text.strip():
                print(f"{text}")
                full_transcription.append(text)
            else:
                print("[No speech detected]")

        print("\n" + "=" * 80)
        print("FULL TRANSCRIPTION:")
        print("=" * 80)
        print(" ".join(full_transcription))
        print("=" * 80)

        return " ".join(full_transcription)

    def stream_from_microphone(self, duration=None):
        """
        Stream and transcribe from microphone in real-time

        Args:
            duration: Maximum recording duration in seconds (None for unlimited)
        """
        if not PYAUDIO_AVAILABLE:
            print("ERROR: pyaudio is required for microphone streaming")
            print("Install it with: pip install pyaudio")
            sys.exit(1)

        print("\nStarting microphone streaming transcription")
        print("Speak into your microphone...")
        print("Press Ctrl+C to stop")
        print("=" * 80)

        self.is_recording = True
        audio_buffer = []

        # Initialize PyAudio
        p = pyaudio.PyAudio()

        # Open microphone stream
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=1024
        )

        start_time = time.time()

        try:
            while self.is_recording:
                # Check duration limit
                if duration and (time.time() - start_time) > duration:
                    break

                # Read audio data
                data = stream.read(1024, exception_on_overflow=False)
                audio_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                audio_buffer.extend(audio_chunk)

                # Process when buffer reaches chunk size
                if len(audio_buffer) >= self.chunk_size:
                    chunk = np.array(audio_buffer[:self.chunk_size])
                    audio_buffer = audio_buffer[self.chunk_size:]

                    # Transcribe in a separate thread to avoid blocking
                    text = self.transcribe_chunk(chunk)
                    if text.strip():
                        print(f"\r{text}", flush=True)

        except KeyboardInterrupt:
            print("\nStopping recording...")

        finally:
            self.is_recording = False
            stream.stop_stream()
            stream.close()
            p.terminate()

        print("\n" + "=" * 80)
        print("Recording stopped")
        print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Real-time streaming transcription with NVIDIA Parakeet"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["file", "microphone"],
        required=True,
        help="Streaming mode: file or microphone"
    )
    parser.add_argument(
        "--audio",
        type=str,
        help="Path to audio file (required for file mode)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="nvidia/parakeet-tdt-0.6b-v3",
        help="Model name (default: nvidia/parakeet-tdt-0.6b-v3)"
    )
    parser.add_argument(
        "--duration",
        type=float,
        help="Maximum recording duration in seconds (microphone mode only)"
    )
    parser.add_argument(
        "--chunk-duration",
        type=float,
        default=2.0,
        help="Audio chunk duration in seconds (default: 2.0)"
    )
    parser.add_argument(
        "--timing",
        action="store_true",
        help="Show timing information for each chunk"
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Use CPU instead of GPU"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output file path for transcription (optional)"
    )

    args = parser.parse_args()

    # Validate arguments
    if args.mode == "file" and not args.audio:
        parser.error("--audio is required for file mode")

    # Initialize transcriber
    transcriber = StreamingTranscriber(args.model, use_gpu=not args.cpu)
    transcriber.chunk_duration = args.chunk_duration
    transcriber.chunk_size = int(transcriber.sample_rate * args.chunk_duration)

    # Run streaming transcription
    result = None
    if args.mode == "file":
        result = transcriber.stream_from_file(args.audio, show_timing=args.timing)
    elif args.mode == "microphone":
        result = transcriber.stream_from_microphone(duration=args.duration)

    # Save to output file if specified
    if args.output and result:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(result)
        print(f"\nTranscription saved to: {args.output}")


if __name__ == "__main__":
    main()
