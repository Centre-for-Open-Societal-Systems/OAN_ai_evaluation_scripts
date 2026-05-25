FROM nvidia/cuda:12.4.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-venv python3.10-dev python3-pip \
    git ffmpeg libsndfile1 wget curl \
    # Azure Speech SDK dependencies
    libssl-dev ca-certificates libasound2 \
    && ln -sf /usr/bin/python3.10 /usr/bin/python3 \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel

RUN pip install --no-cache-dir \
    torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

RUN pip install --no-cache-dir \
    'numpy<2' \
    'datasets[audio]==2.18.0' \
    'transformers<5' \
    jiwer \
    librosa \
    soundfile \
    accelerate \
    sentencepiece \
    protobuf \
    azure-cognitiveservices-speech

COPY azure_asr_benchmark.py /app/azure_asr_benchmark.py
COPY azure_tts_benchmark.py /app/azure_tts_benchmark.py

WORKDIR /workspace

CMD ["python3", "/app/azure_asr_benchmark.py"]
