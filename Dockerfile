# Use NVIDIA CUDA base image for GPU support
FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    python3-dev \
    git \
    wget \
    curl \
    libsndfile1 \
    ffmpeg \
    sox \
    portaudio19-dev \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN python3 -m pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA support
RUN pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install NeMo toolkit with ASR support
RUN pip3 install nemo_toolkit[asr]

# Install additional dependencies for audio processing and streaming
RUN pip3 install \
    librosa \
    soundfile \
    pyaudio \
    pydub \
    numpy \
    scipy \
    matplotlib

# Install FastAPI and web dependencies
RUN pip3 install \
    fastapi \
    uvicorn[standard] \
    websockets \
    python-multipart

# Set working directory
WORKDIR /app

# Copy application files
COPY scripts/ /app/scripts/
COPY audio/ /app/audio/
COPY app/ /app/app/

# Create necessary directories
RUN mkdir -p /app/models /app/output

# Expose port for web interface
EXPOSE 8000

# Default command - run the web app
CMD ["python3", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
