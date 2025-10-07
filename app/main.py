"""
VoiceScribe - Real-time Speech-to-Text Web Application
FastAPI backend with WebSocket support
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pathlib import Path
import json
import base64
import io
import wave
import time
from datetime import datetime
import asyncio
import numpy as np
import soundfile as sf

app = FastAPI(title="VoiceScribe", version="1.0.0")

# Global model instance (loaded once)
asr_model = None

# Store transcription sessions
sessions = {}


class TranscriptionSession:
    """Manage a single transcription session"""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.audio_chunks = []
        self.transcripts = []
        self.start_time = time.time()
        self.is_active = True

    def add_audio_chunk(self, audio_data):
        """Add audio chunk to session"""
        self.audio_chunks.append(audio_data)

    def add_transcript(self, text: str, timestamp: float = None):
        """Add transcript to session"""
        if timestamp is None:
            timestamp = time.time() - self.start_time

        self.transcripts.append({
            "text": text,
            "timestamp": timestamp,
            "datetime": datetime.now().isoformat()
        })

    def get_full_transcript(self):
        """Get complete transcript"""
        return " ".join([t["text"] for t in self.transcripts])

    def save_audio(self, filepath: str):
        """Save combined audio to file"""
        if not self.audio_chunks:
            return False

        # Combine all audio chunks
        audio_data = np.concatenate(self.audio_chunks)
        sf.write(filepath, audio_data, 16000)
        return True


def load_asr_model():
    """Load Parakeet ASR model (lazy loading)"""
    global asr_model

    if asr_model is not None:
        return asr_model

    print("[INFO] Loading Parakeet ASR model...")
    try:
        import nemo.collections.asr as nemo_asr
        asr_model = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v3")
        print("[OK] Model loaded successfully")
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        raise

    return asr_model


def transcribe_audio_chunk(audio_data: np.ndarray, sample_rate: int = 16000):
    """Transcribe a single audio chunk"""
    model = load_asr_model()

    # Save to temporary file (NeMo expects file paths)
    temp_file = f"/tmp/audio_chunk_{int(time.time() * 1000)}.wav"
    sf.write(temp_file, audio_data, sample_rate)

    try:
        # Transcribe
        result = model.transcribe([temp_file])
        text = result[0].text if result else ""
        return text
    except Exception as e:
        print(f"[ERROR] Transcription failed: {e}")
        return ""
    finally:
        # Clean up
        import os
        if os.path.exists(temp_file):
            os.remove(temp_file)


@app.on_event("startup")
async def startup_event():
    """Initialize on startup"""
    print("[INFO] VoiceScribe starting up...")
    print("[INFO] Loading Parakeet ASR model on startup...")
    load_asr_model()
    print("[INFO] Model loaded and ready!")


@app.get("/")
async def root():
    """Serve the main page"""
    return HTMLResponse(content=open("/app/app/static/index.html").read())


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return JSONResponse({
        "status": "healthy",
        "model_loaded": asr_model is not None,
        "active_sessions": len([s for s in sessions.values() if s.is_active])
    })


@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    """WebSocket endpoint for real-time transcription"""
    await websocket.accept()

    session_id = f"session_{int(time.time() * 1000)}"
    session = TranscriptionSession(session_id)
    sessions[session_id] = session

    print(f"[INFO] New transcription session: {session_id}")

    # Send session info
    await websocket.send_json({
        "type": "session_start",
        "session_id": session_id,
        "timestamp": datetime.now().isoformat()
    })

    audio_buffer = []

    try:
        while True:
            # Receive audio data from client
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            data = message.get("text")
            if not data:
                continue

            try:
                msg = json.loads(data)
                msg_type = msg.get("type")

                if msg_type == "audio":
                    # Decode base64 audio data
                    audio_base64 = msg.get("data")
                    audio_bytes = base64.b64decode(audio_base64)

                    # Convert to numpy array (assuming float32)
                    audio_array = np.frombuffer(audio_bytes, dtype=np.float32)
                    audio_buffer.extend(audio_array)
                    session.add_audio_chunk(audio_array)

                    print(f"[INFO] Buffer size: {len(audio_buffer)} samples ({len(audio_buffer)/16000:.1f}s)")

                elif msg_type == "stop":
                    # Process all recorded audio at once for better accuracy
                    print(f"[INFO] Processing full recording: {len(audio_buffer)} samples ({len(audio_buffer)/16000:.1f}s)")

                    if audio_buffer:
                        chunk = np.array(audio_buffer)

                        print(f"[INFO] Transcribing full audio...")
                        start_time = time.time()
                        text = transcribe_audio_chunk(chunk)
                        elapsed = time.time() - start_time
                        print(f"[INFO] Transcription took {elapsed:.2f}s: {text}")

                        if text.strip():
                            session.add_transcript(text)
                            await websocket.send_json({
                                "type": "transcript",
                                "text": text,
                                "timestamp": time.time() - session.start_time,
                                "session_id": session_id
                            })

                    session.is_active = False

                    # Send completion message
                    await websocket.send_json({
                        "type": "session_end",
                        "session_id": session_id,
                        "full_transcript": session.get_full_transcript(),
                        "duration": time.time() - session.start_time
                    })

                    print(f"[INFO] Session {session_id} ended")
                    break

            except json.JSONDecodeError:
                print("[ERROR] Invalid JSON received")
                continue
            except Exception as e:
                print(f"[ERROR] Processing error: {e}")
                await websocket.send_json({
                    "type": "error",
                    "message": str(e)
                })

    except WebSocketDisconnect:
        print(f"[INFO] Client disconnected: {session_id}")
        session.is_active = False
    except Exception as e:
        print(f"[ERROR] WebSocket error: {e}")
    finally:
        # Clean up
        if session_id in sessions:
            sessions[session_id].is_active = False


@app.get("/sessions")
async def get_sessions():
    """Get all transcription sessions"""
    return JSONResponse({
        "sessions": [
            {
                "session_id": sid,
                "start_time": session.start_time,
                "is_active": session.is_active,
                "transcript_count": len(session.transcripts),
                "full_transcript": session.get_full_transcript()
            }
            for sid, session in sessions.items()
        ]
    })


@app.get("/session/{session_id}")
async def get_session(session_id: str):
    """Get specific session details"""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    return JSONResponse({
        "session_id": session_id,
        "start_time": session.start_time,
        "is_active": session.is_active,
        "transcripts": session.transcripts,
        "full_transcript": session.get_full_transcript()
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
