FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    git ffmpeg libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

# Pin transformers<5 so it stays compatible with torch 2.3.0.
# transformers_stream_generator omitted — it upgrades transformers to 5.x.
RUN pip install --no-cache-dir \
    "torch==2.3.0" "torchaudio==2.3.0" \
    "transformers>=4.40.0,<5.0" \
    "fastapi[standard]" uvicorn soundfile numpy matplotlib pydub rjieba wandb datasets \
    accelerate cached_path ema_pytorch hydra-core jieba librosa \
    pypinyin safetensors tomli torchdiffeq \
    unidecode vocos x_transformers \
    bitsandbytes einops loguru && \
    pip install --no-cache-dir f5-tts --no-deps

COPY server.py .

ENV LD_LIBRARY_PATH=/opt/conda/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH

EXPOSE 80

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "80"]
