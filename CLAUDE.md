# Project Instructions for Claude Code

## Project Context
**Name:** VoiceScribe - Real-time Speech-to-Text
**Stack:** Python, FastAPI, NVIDIA NeMo (Parakeet 0.6B), WebSocket, Docker, CUDA
**Purpose:** Real-time speech transcription using NVIDIA's Parakeet ASR model with modern web interface

## Project Structure
```
/app/main.py              - FastAPI web server with WebSocket for real-time transcription
/app/static/index.html    - Modern web UI for recording and transcription
/scripts/
  basic_transcribe.py     - CLI tool for batch audio file transcription
  streaming_transcribe.py - CLI tool for real-time streaming transcription
/audio/                   - Input audio files (WAV, MP3, FLAC, OGG, M4A)
/models/                  - Cached Parakeet ASR models (gitignored)
/output/                  - Transcription outputs (gitignored)
Dockerfile                - NVIDIA CUDA base with PyTorch and NeMo
docker-compose.yml        - Container orchestration with GPU support
```

## Critical Rules

### Audio Processing
- All audio must be resampled to 16kHz for Parakeet model compatibility
- Audio chunks should be NumPy arrays with float32 dtype
- NeMo ASR models require file paths, not in-memory audio - always save to temp files first
- Maximum audio segment duration: 24 minutes (model limitation)

### Model Management
- Use lazy loading pattern for Parakeet model (load on first request, not import)
- Model ID: `nvidia/parakeet-tdt-0.6b-v3` (multilingual) or `nvidia/parakeet-tdt-0.6b-v2` (English only)
- Cache models in `/app/models/` directory to avoid re-downloading
- Model loads on app startup for web server to ensure fast first transcription

### WebSocket Protocol
- Message format must be JSON with `type` field
- Audio data must be base64-encoded float32 array
- Expected message types: `audio`, `stop`
- Response types: `session_start`, `transcript`, `session_end`, `error`

### Error Handling
- Always clean up temporary audio files in try-finally blocks
- Log all errors with `[ERROR]` prefix for easy grep filtering
- Return empty string on transcription failure, never raise to client
- Use ASCII characters only in console output (Windows compatibility)

### Docker & GPU
- Container requires NVIDIA Container Toolkit for GPU acceleration
- GPU is optional - scripts support `--cpu` flag for CPU-only inference
- Port 8000 exposed for web interface
- All volume mounts are bidirectional for easy development

## Code Conventions

### Logging Format
```python
print("[INFO] Message")   # General information
print("[OK] Message")     # Success confirmation
print("[ERROR] Message")  # Error conditions
print("[WARN] Message")   # Warnings
```

### Transcription Scripts
- Use argparse for all CLI arguments
- Support both single file and batch directory processing
- Always display processing time and WER if available
- Output format: plain text with optional timestamps

### Session Management
- Each WebSocket connection creates a unique `TranscriptionSession`
- Session ID format: `session_{unix_timestamp_ms}`
- Store all audio chunks in session for potential re-transcription or export
- Clean up inactive sessions to prevent memory leaks

## Testing Requirements

### Manual Testing
1. Test basic transcription: `python scripts/basic_transcribe.py --audio audio/sample.wav`
2. Test streaming: `python scripts/streaming_transcribe.py --mode file --audio audio/sample.wav`
3. Test web interface: Start server, open http://localhost:8000, record audio
4. Test CPU fallback: Add `--cpu` flag to any script

### Docker Testing
```bash
# Build and start
docker-compose up --build -d

# Enter container
docker exec -it parakeet-speech-to-text /bin/bash

# Test inside container
python /app/scripts/basic_transcribe.py --audio /app/audio/sample.wav
```

## Output Formats

### Transcription Response (WebSocket)
```json
{
  "type": "transcript",
  "text": "Transcribed text here.",
  "timestamp": 1.234,
  "session_id": "session_1234567890"
}
```

### Session End Response
```json
{
  "type": "session_end",
  "session_id": "session_1234567890",
  "full_transcript": "Complete transcription text.",
  "duration": 5.678
}
```

### CLI Output Format
```
[INFO] Loading model...
[OK] Model loaded
[INFO] Processing audio file: sample.wav
[INFO] Transcription: "Hello world"
[INFO] Processing time: 0.45s
```

## Examples

### Example 1: Adding New CLI Script
**Task:** Create a script for batch transcription with progress bar

**Key Requirements:**
```python
# Must use argparse for arguments
# Must load model once and reuse
# Must handle errors without crashing
# Must log with [INFO]/[ERROR] prefixes
# Must clean up temp files

import argparse
from tqdm import tqdm  # Add to requirements.txt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-dir", required=True)
    args = parser.parse_args()

    # Load model once
    print("[INFO] Loading Parakeet ASR model...")
    model = load_model()

    # Process with progress
    files = list(Path(args.audio_dir).glob("*.wav"))
    for file in tqdm(files, desc="Transcribing"):
        try:
            result = transcribe(model, file)
            print(f"[OK] {file.name}: {result}")
        except Exception as e:
            print(f"[ERROR] {file.name}: {e}")
```

### Example 2: Adding Real-time Streaming to Web UI
**Task:** Update WebSocket to send partial results during long audio

**Key Changes:**
```python
# In main.py websocket handler:
# Instead of buffering all audio, process chunks periodically

CHUNK_DURATION = 3.0  # seconds
SAMPLES_PER_CHUNK = int(16000 * CHUNK_DURATION)

audio_buffer = []

while True:
    # ... receive audio ...
    audio_buffer.extend(audio_array)

    # Process when buffer is large enough
    if len(audio_buffer) >= SAMPLES_PER_CHUNK:
        chunk = np.array(audio_buffer[:SAMPLES_PER_CHUNK])
        audio_buffer = audio_buffer[SAMPLES_PER_CHUNK:]

        text = transcribe_audio_chunk(chunk)
        if text.strip():
            await websocket.send_json({
                "type": "partial_transcript",  # New type
                "text": text,
                "is_final": False
            })
```

## Notes

### Performance Considerations
- GPU transcription: ~1 second per hour of audio
- CPU transcription: ~10-30x slower than GPU
- Model download: ~600MB (first run only)
- RAM usage: ~2GB for model + audio buffer

### Known Limitations
- Parakeet v3 supports 25 European languages, not global
- Maximum 24-minute audio segments (split longer files)
- Requires 16kHz sample rate (auto-resampled if different)
- No speaker diarization (single speaker assumed)

### Future Enhancements
- Add speaker diarization with pyannote.audio
- Implement confidence scores in output
- Add support for custom vocabulary/domain adaptation
- Build batch processing queue for large jobs
- Add export to SRT/VTT subtitle formats
