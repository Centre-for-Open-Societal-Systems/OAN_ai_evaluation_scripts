FROM nvidia/cuda:12.4.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-venv python3.10-dev python3-pip \
    git ffmpeg libsndfile1 wget curl \
    && ln -sf /usr/bin/python3.10 /usr/bin/python3 \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel

RUN pip install --no-cache-dir \
    torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# Clone and install F5-TTS
RUN git clone https://github.com/SWivid/F5-TTS.git /app/F5-TTS
RUN pip install --no-cache-dir -e /app/F5-TTS

# Patch utils_infer.py: allow vocab-size mismatch when loading custom checkpoints
COPY patch_f5tts.py /app/patch_f5tts.py
RUN python3 /app/patch_f5tts.py

# Evaluation + audio deps
RUN pip install --no-cache-dir \
    "accelerate>=0.33.0" \
    "datasets[audio]==2.18.0" \
    "numpy<2" \
    soundfile \
    librosa \
    transformers \
    jiwer \
    sentencepiece

# torchcodec requires libnvrtc.so.13 absent in CUDA 12.4 — remove it
RUN pip uninstall -y torchcodec || true

COPY f5tts_benchmark.py /app/f5tts_benchmark.py

WORKDIR /workspace

CMD ["python3", "/app/f5tts_benchmark.py"]
