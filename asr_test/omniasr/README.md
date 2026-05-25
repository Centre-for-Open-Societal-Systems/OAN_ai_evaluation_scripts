# OmniASR Benchmark

Benchmarks the `omniASR_LLM_7B_v2` model (7B parameter LLM-based ASR) on 4 Amharic speech datasets.

This runs in a separate Docker container because `omnilingual-asr` has conflicting dependencies (`datasets==1.8`, `numpy==1.19.4`) that break the main benchmark.

## Requirements

- **GPU**: Ampere+ (A10G, A100) — bfloat16 required, T4 will not work
- **GPU VRAM**: 16GB+ (tested on A10G 24GB)
- **System RAM**: 16GB+ (add swap if only 16GB — model load uses ~15GB RAM)
- **Disk**: ~50GB free (14GB Docker image + 29GB model download + datasets)
- **Instance tested on**: AWS `g5.xlarge` (A10G, 16GB RAM + 16GB swap)

## How to run

### Option 1: Using run_docker.sh (recommended)

```bash
# On the EC2 instance, after uploading files:
cd ~/omniasr
chmod +x run_docker.sh
sudo bash run_docker.sh
```

This builds the Docker image, runs the benchmark with GPU access, and saves results to `/data/evaluation/`.

### Option 2: Manual

```bash
# Build
docker build -t omniasr-benchmark .

# Run
docker run --rm \
    --gpus all \
    --shm-size=8g \
    -v /data/evaluation:/workspace \
    -v /data/evaluation/hf_cache:/root/.cache/huggingface \
    omniasr-benchmark
```

The HF cache mount (`hf_cache`) saves the 29GB model download so it persists between runs.

### Option 3: Interactive (for debugging)

```bash
docker run --rm -it \
    --gpus all \
    --shm-size=8g \
    -v /data/evaluation:/workspace \
    -v /data/evaluation/hf_cache:/root/.cache/huggingface \
    omniasr-benchmark bash

# Inside container:
python3 /app/omniasr_benchmark.py
```

## EC2 setup (if starting from scratch)

```bash
# Mount data volume
sudo mkfs.ext4 /dev/nvme1n1        # only first time
sudo mkdir -p /data
sudo mount /dev/nvme1n1 /data
sudo mkdir -p /data/evaluation /data/docker
sudo chown ec2-user:ec2-user /data/evaluation

# Move Docker storage to large volume
sudo systemctl stop docker
sudo rm -rf /var/lib/docker
sudo ln -s /data/docker /var/lib/docker
sudo systemctl start docker

# Add swap (needed if instance has only 16GB RAM)
sudo fallocate -l 16G /data/swapfile
sudo chmod 600 /data/swapfile
sudo mkswap /data/swapfile
sudo swapon /data/swapfile

# Upload files from local machine
scp -i nwkey2.pem omniasr_benchmark.py Dockerfile run_docker.sh ec2-user@<IP>:~/omniasr/
```

## Output

Results are written to `/data/evaluation/` (mounted as `/workspace`):

| File | Description |
|------|-------------|
| `omniasr_benchmark_results.csv` | Summary: WER, CER, latency per dataset |
| `omniasr_benchmark_samples.csv` | Per-sample: ref text, prediction, individual WER/CER |

## Known issues

| Issue | Fix |
|-------|-----|
| `fairseq2 requires CUDA 12.8 build` | Dockerfile uses variant wheel from `fair.pkg.atmeta.com/fairseq2/whl/pt2.6.0/cu124` |
| OOM killed during model load | Add 16GB swap: `sudo fallocate -l 16G /data/swapfile && sudo mkswap /data/swapfile && sudo swapon /data/swapfile` |
| `ASRInferencePipeline is not callable` | Use `pipe.transcribe([path], lang=['amh_Ethi'])` not `pipe(audio)` |
| T4 GPU fails with bfloat16 error | Use A10G or A100 instance (g5.xlarge or higher) |
