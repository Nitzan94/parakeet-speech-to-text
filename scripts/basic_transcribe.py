#!/usr/bin/env python3
"""
Basic speech-to-text transcription using NVIDIA Parakeet model
"""

import os
import sys
import argparse
import time
import nemo.collections.asr as nemo_asr


def load_model(model_name="nvidia/parakeet-tdt-0.6b-v3", use_gpu=True):
    """
    Load the Parakeet ASR model

    Args:
        model_name: Model name from Hugging Face or NGC
        use_gpu: Whether to use GPU for inference

    Returns:
        Loaded ASR model
    """
    print(f"Loading model: {model_name}")
    start_time = time.time()

    model = nemo_asr.models.ASRModel.from_pretrained(model_name)

    if use_gpu:
        model = model.cuda()
    else:
        model = model.cpu()

    load_time = time.time() - start_time
    print(f"Model loaded in {load_time:.2f} seconds")

    return model


def transcribe_audio(model, audio_path, with_timestamps=False):
    """
    Transcribe an audio file

    Args:
        model: Loaded ASR model
        audio_path: Path to audio file
        with_timestamps: Whether to include timestamps

    Returns:
        Transcription result
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    print(f"\nTranscribing: {audio_path}")
    start_time = time.time()

    # Transcribe with or without timestamps
    hypotheses = model.transcribe([audio_path], timestamps=with_timestamps)

    transcription_time = time.time() - start_time

    # Get the transcription text
    text = hypotheses[0].text

    print(f"\nTranscription completed in {transcription_time:.2f} seconds")
    print(f"\n{'='*80}")
    print(f"TRANSCRIPTION:")
    print(f"{'='*80}")
    print(text)
    print(f"{'='*80}\n")

    # If timestamps were requested, print them
    if with_timestamps:
        print(f"\n{'='*80}")
        print(f"WORD-LEVEL TIMESTAMPS:")
        print(f"{'='*80}")

        word_timestamps = hypotheses[0].timestamp.get('word', [])
        for stamp in word_timestamps:
            start = stamp.get('start', stamp.get('start_offset', 'N/A'))
            end = stamp.get('end', stamp.get('end_offset', 'N/A'))
            word = stamp.get('word', stamp.get('text', 'N/A'))
            print(f"{start:.2f}s - {end:.2f}s : {word}")

        print(f"{'='*80}\n")

    return hypotheses[0]


def transcribe_batch(model, audio_files, batch_size=8):
    """
    Transcribe multiple audio files in batch

    Args:
        model: Loaded ASR model
        audio_files: List of audio file paths
        batch_size: Batch size for processing

    Returns:
        List of transcription results
    """
    print(f"\nTranscribing {len(audio_files)} files with batch size {batch_size}")
    start_time = time.time()

    hypotheses = model.transcribe(audio_files, batch_size=batch_size)

    transcription_time = time.time() - start_time

    print(f"\nBatch transcription completed in {transcription_time:.2f} seconds")
    print(f"Average time per file: {transcription_time/len(audio_files):.2f} seconds")

    for i, (audio_file, hyp) in enumerate(zip(audio_files, hypotheses)):
        print(f"\n[{i+1}/{len(audio_files)}] {os.path.basename(audio_file)}:")
        print(f"  {hyp.text}")

    return hypotheses


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe audio using NVIDIA Parakeet model"
    )
    parser.add_argument(
        "--audio",
        type=str,
        required=True,
        help="Path to audio file or directory containing audio files"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="nvidia/parakeet-tdt-0.6b-v3",
        help="Model name (default: nvidia/parakeet-tdt-0.6b-v3)"
    )
    parser.add_argument(
        "--timestamps",
        action="store_true",
        help="Include word-level timestamps"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for processing multiple files (default: 8)"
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

    # Load model
    model = load_model(args.model, use_gpu=not args.cpu)

    # Check if audio path is a file or directory
    if os.path.isfile(args.audio):
        # Single file transcription
        result = transcribe_audio(model, args.audio, args.timestamps)

        # Save to output file if specified
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(result.text)
            print(f"Transcription saved to: {args.output}")

    elif os.path.isdir(args.audio):
        # Batch transcription for directory
        audio_files = [
            os.path.join(args.audio, f)
            for f in os.listdir(args.audio)
            if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg', '.m4a'))
        ]

        if not audio_files:
            print(f"No audio files found in: {args.audio}")
            sys.exit(1)

        results = transcribe_batch(model, audio_files, args.batch_size)

        # Save to output file if specified
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                for audio_file, result in zip(audio_files, results):
                    f.write(f"{os.path.basename(audio_file)}:\n")
                    f.write(f"{result.text}\n\n")
            print(f"\nTranscriptions saved to: {args.output}")

    else:
        print(f"Error: {args.audio} is not a valid file or directory")
        sys.exit(1)


if __name__ == "__main__":
    main()
