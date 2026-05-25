FROM nvidia/cuda:12.4.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV COQUI_TOS_AGREED=1
ENV TORCH_FORCE_WEIGHTS_ONLY_LOAD=0

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-venv python3.10-dev python3-pip \
    git ffmpeg libsndfile1 wget curl \
    && ln -sf /usr/bin/python3.10 /usr/bin/python3 \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel

RUN pip install --no-cache-dir \
    torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# Pin transformers<4.46 to keep BeamSearchScorer (needed by Coqui TTS)
RUN pip install --no-cache-dir \
    'numpy<2' \
    'datasets[audio]==2.18.0' \
    'transformers>=4.42,<4.46' \
    jiwer \
    librosa \
    soundfile \
    accelerate \
    sentencepiece \
    protobuf

# Coqui TTS for XTTS-v2, uroman for Amharic romanization (MMS-TTS)
RUN pip install --no-cache-dir --no-deps TTS
RUN pip install --no-cache-dir uroman epitran huggingface_hub \
    coqpit trainer anyascii bangla bnnumerizer bnunicodenormalizer \
    cython einops encodec flask g2pkk gruut hangul-romanize inflect \
    jamo jieba matplotlib nltk num2words pypinyin pysbd spacy \
    umap-learn unidecode

COPY tts_test_automate.py /app/tts_test_automate.py

WORKDIR /workspace

CMD ["python3", "/app/tts_test_automate.py"]
