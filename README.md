# 🎤 VoiceScribe - Real-time Speech-to-Text

Real-time speech-to-text transcription using NVIDIA's Parakeet 0.6B model with a modern web interface.

## 📋 Features

### Core Features
- ✅ **High Accuracy**: Word Error Rate of only 6.05%
- ⚡ **Fast Processing**: Transcribe 1 hour of audio in ~1 second (with GPU)
- 🌍 **Multilingual**: Supports 25 European languages
- 🎯 **Timestamps**: Word-level timestamp support
- 🎙️ **Real-time Streaming**: Process audio as you speak
- 🐳 **Docker Ready**: Complete containerized setup

### Web Application
- 🌐 **Modern Web Interface**: Beautiful, responsive UI
- 🔴 **Live Recording**: Click and speak - see transcription in real-time
- 📊 **Statistics**: Word count, duration, segments
- 💾 **Export**: Save transcripts as TXT files
- 🎨 **Clean Design**: Intuitive and easy to use

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- NVIDIA GPU (optional but recommended)
- NVIDIA Container Toolkit (for GPU support)

### 1. Build the Docker Image

```bash
docker-compose build
```

### 2. Start the Container

```bash
docker-compose up -d
```

### 3. Enter the Container

```bash
docker exec -it parakeet-speech-to-text /bin/bash
```

## 📖 Usage

### Basic Transcription

Transcribe a single audio file:

```bash
python /app/scripts/basic_transcribe.py --audio /app/audio/sample.wav
```

With timestamps:

```bash
python /app/scripts/basic_transcribe.py --audio /app/audio/sample.wav --timestamps
```

Batch transcription (directory):

```bash
python /app/scripts/basic_transcribe.py --audio /app/audio/ --batch-size 8
```

Save output to file:

```bash
python /app/scripts/basic_transcribe.py --audio /app/audio/sample.wav --output /app/output/transcription.txt
```

### Streaming Transcription

Stream from audio file (simulated real-time):

```bash
python /app/scripts/streaming_transcribe.py --mode file --audio /app/audio/sample.wav
```

Stream from microphone (real-time):

```bash
python /app/scripts/streaming_transcribe.py --mode microphone --duration 30
```

With timing information:

```bash
python /app/scripts/streaming_transcribe.py --mode file --audio /app/audio/sample.wav --timing
```

Custom chunk duration:

```bash
python /app/scripts/streaming_transcribe.py --mode file --audio /app/audio/sample.wav --chunk-duration 3.0
```

## 🔧 Advanced Options

### Choose Different Model

Use English-only model (v2):

```bash
python /app/scripts/basic_transcribe.py --audio /app/audio/sample.wav --model nvidia/parakeet-tdt-0.6b-v2
```

Use multilingual model (v3 - default):

```bash
python /app/scripts/basic_transcribe.py --audio /app/audio/sample.wav --model nvidia/parakeet-tdt-0.6b-v3
```

### CPU Mode

If you don't have a GPU:

```bash
python /app/scripts/basic_transcribe.py --audio /app/audio/sample.wav --cpu
```

⚠️ **Note**: CPU processing is significantly slower than GPU.

## 📁 Project Structure

```
parakeet-speech-to-text/
├── Dockerfile              # Docker image definition
├── docker-compose.yml      # Docker Compose configuration
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── scripts/
│   ├── basic_transcribe.py      # Basic transcription script
│   └── streaming_transcribe.py  # Streaming transcription script
├── audio/                 # Input audio files
├── models/                # Downloaded models cache
└── output/                # Transcription outputs
```

## 🎯 Supported Audio Formats

- WAV
- MP3
- FLAC
- OGG
- M4A

## 📊 Model Information

### Parakeet v3 (Multilingual)
- **Parameters**: 600M
- **Languages**: 25 European languages
- **Features**: Punctuation, capitalization, timestamps
- **Max Duration**: 24 minutes per segment

### Parakeet v2 (English)
- **Parameters**: 600M
- **Language**: English only
- **Performance**: Slightly faster than v3

## 🛠️ Troubleshooting

### GPU Not Detected

Make sure NVIDIA Container Toolkit is installed:

```bash
# Install NVIDIA Container Toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

### Audio Quality Issues

- Ensure audio is at least 16kHz sample rate
- Use mono audio when possible
- Minimize background noise

### Out of Memory

- Reduce batch size: `--batch-size 4`
- Use CPU mode: `--cpu`
- Process shorter audio segments

## 🔗 Resources

- [NVIDIA NeMo Toolkit](https://github.com/NVIDIA/NeMo)
- [Parakeet Model on Hugging Face](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
- [NeMo ASR Documentation](https://docs.nvidia.com/deeplearning/nemo/user-guide/docs/en/stable/asr/intro.html)

## 📝 License

This project uses NVIDIA's Parakeet model, which is licensed under CC-BY-4.0.

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

---

**Built with ❤️ using NVIDIA NeMo and Parakeet**
