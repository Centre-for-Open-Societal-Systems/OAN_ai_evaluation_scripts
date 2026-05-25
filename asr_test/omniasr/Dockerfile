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

# PyTorch 2.6.0 + torchaudio (cu124)
RUN pip install --no-cache-dir \
    torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# Common dependencies (same versions as main benchmark)
RUN pip install --no-cache-dir \
    'numpy<2' \
    'datasets[audio]==2.18.0' \
    'transformers<5' \
    jiwer \
    librosa \
    soundfile \
    accelerate \
    sentencepiece \
    protobuf

# Intel TBB (required by fairseq2)
RUN pip install --no-cache-dir tbb
ENV LD_LIBRARY_PATH="/usr/local/lib/python3.10/dist-packages/tbb:${LD_LIBRARY_PATH}"

# fairseq2 — install variant-specific wheels for PyTorch 2.6 + CUDA 12.4
RUN pip install --no-cache-dir --no-deps fairseq2==0.5.2 fairseq2n==0.5.2 \
    --extra-index-url https://fair.pkg.atmeta.com/fairseq2/whl/pt2.6.0/cu124

# omnilingual-asr — installed with --no-deps (declares ancient datasets==1.8, numpy==1.19.4)
RUN pip install --no-cache-dir --no-deps omnilingual-asr==0.2.0

# omniasr runtime dependencies (--no-deps means we must install these manually)
RUN pip install --no-cache-dir 'polars>=1.29.0' kenlm importlib_resources 'ruamel.yaml' \
    rich tiktoken retrying numba pandas

COPY omniasr_benchmark.py /app/omniasr_benchmark.py

WORKDIR /workspace

CMD ["python3", "/app/omniasr_benchmark.py"]
