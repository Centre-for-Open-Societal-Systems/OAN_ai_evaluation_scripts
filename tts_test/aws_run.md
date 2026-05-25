# Amharic TTS Benchmark — AWS Run Guide

## Compatible Package Versions

| Package | Version | Notes |
|---------|---------|-------|
| **CUDA (base image)** | 12.4.0-devel | `nvidia/cuda:12.4.0-devel-ubuntu22.04` |
| **Python** | 3.10 | Ubuntu 22.04 default; best wheel availability |
| **PyTorch** | 2.6.0+cu124 | Must match CUDA 12.4; from `https://download.pytorch.org/whl/cu124` |
| **torchaudio** | 2.6.0+cu124 | Must match PyTorch version exactly |
| **transformers** | <5 (e.g. 4.x) | v5+ has breaking huggingface_hub changes |
| **datasets** | 2.18.0 | Supports `trust_remote_code=True` for google/fleurs |
| **TTS** | latest | Coqui TTS library for XTTS-v2 voice cloning |
| **numpy** | >=1.24, <2 | v2 breaks several downstream packages |
| **jiwer** | latest | WER/CER computation |
| **librosa** | latest | Audio resampling |
| **soundfile** | latest | Audio I/O |
| **accelerate** | latest | HuggingFace model loading |
| **sentencepiece** | latest | Required by SeamlessM4T tokenizer |
| **protobuf** | latest | Required by sentencepiece |

### Known Incompatibilities

- `torchcodec` latest requires PyTorch 2.7+ — breaks audio loading if installed with PyTorch 2.6
- `transformers >= 5.3` is incompatible with `huggingface_hub >= 0.36`
- Some Coqui TTS versions may have dependency conflicts with newer numpy — use `numpy<2`

### Memory Requirements

This benchmark loads **3 types of models co-resident on GPU**:
1. **TTS model** (swapped per model): XTTS-v2 (~2GB), MMS-TTS (~300MB), SeamlessM4T (~5GB in fp16)
2. **ASR evaluator** (MMS-1b-all): ~2GB — kept loaded for the entire run
3. **MOS predictor** (UTMOS): ~100MB — kept loaded for the entire run

Recommended minimum: **`g4dn.xlarge`** (16GB GPU, T4) or larger. SeamlessM4T in fp16 is the most memory-intensive model.

## EC2 Instance Setup

### Prerequisites

- EC2 instance with GPU (e.g., `g4dn.xlarge` or `p3.2xlarge`)
- NVIDIA drivers installed
- Docker with NVIDIA Container Toolkit (`nvidia-docker`)
- SSH key: `nwkey2.pem`
- `HF_TOKEN` environment variable set (required for `mozilla/common_voice_11_0`)

### Mounting the Data Volume

The instance has an 8GB root volume (too small for Docker images) and a 209GB secondary volume. Mount it:

```bash
# Check block devices
lsblk

# Format (only first time — this erases data!)
sudo mkfs.ext4 /dev/nvme1n1

# Mount
sudo mkdir -p /data
sudo mount /dev/nvme1n1 /data

# Move Docker storage to the large volume
sudo systemctl stop docker
sudo rm -rf /var/lib/docker
sudo mkdir -p /data/docker
sudo ln -s /data/docker /var/lib/docker
sudo systemctl start docker

# Create evaluation output directory
sudo mkdir -p /data/evaluation
sudo chown ec2-user:ec2-user /data/evaluation
```

> **Note:** After every reboot, re-run the mount command:
> ```bash
> sudo mount /dev/nvme1n1 /data
> ```
> To make it persistent across reboots, add to `/etc/fstab`:
> ```
> /dev/nvme1n1  /data  ext4  defaults,nofail  0  2
> ```

### Uploading Files

From your local machine:

```bash
scp -i nwkey2.pem Dockerfile run_docker.sh tts_test_automate.py ec2-user@<EC2_IP>:~/evaluation/
```

### Setting HF_TOKEN

On the EC2 instance, export your Hugging Face token (required for Common Voice access):

```bash
export HF_TOKEN="hf_your_token_here"
```

### Running the Benchmark

#### Option 1: Using run_docker.sh (recommended)

```bash
cd ~/evaluation
chmod +x run_docker.sh
sudo -E bash run_docker.sh
```

> **Note:** Use `sudo -E` to pass the `HF_TOKEN` environment variable into the Docker container.

This will:
1. Build the Docker image `omni-tts-benchmark`
2. Run the container with GPU access (`--gpus all`)
3. Pass `HF_TOKEN` into the container
4. Mount `/data/evaluation` as `/workspace` inside the container
5. Execute `tts_test_automate.py`

#### Option 2: Manual Docker commands

```bash
# Build
cd ~/evaluation
docker build -t omni-tts-benchmark .

# Run with GPU
docker run --rm \
    --gpus all \
    --shm-size=8g \
    -e HF_TOKEN="$HF_TOKEN" \
    -v /data/evaluation:/workspace \
    omni-tts-benchmark

# Or run interactively (for debugging)
docker run --rm -it \
    --gpus all \
    --shm-size=8g \
    -e HF_TOKEN="$HF_TOKEN" \
    -v /data/evaluation:/workspace \
    omni-tts-benchmark bash

# Inside the container, run manually:
python3 /app/tts_test_automate.py
```

#### Option 3: Run via SSH from local machine

```bash
ssh -i nwkey2.pem ec2-user@<EC2_IP> "cd ~/evaluation && export HF_TOKEN='...' && sudo -E bash run_docker.sh"
```

### Output Files

Results are written to `/data/evaluation/` (mounted as `/workspace` in the container):

| File | Description |
|------|-------------|
| `tts_benchmark_results.csv` | Aggregate results: MOS, WER, CER, latency, RTF per model+dataset (12 rows) |
| `tts_benchmark_samples.csv` | Per-sample results: individual MOS, WER, CER, ASR transcription for each sample |

### Troubleshooting

| Error | Fix |
|-------|-----|
| `no space left on device` | Mount the 209GB volume and move Docker storage (see above) |
| `401 Client Error: Unauthorized` | Set `HF_TOKEN` — required for `mozilla/common_voice_11_0` |
| `Could not load libtorchcodec` | Uninstall `torchcodec` — let datasets use soundfile |
| `Dataset scripts are no longer supported` | Use `datasets==2.21.0` with `trust_remote_code=True` |
| `CUDA out of memory` | SeamlessM4T is large; ensure fp16 is used, or use a GPU with more VRAM |
| `XTTS: Language not supported` | XTTS-v2 may not natively support Amharic; check Coqui docs for language codes |
| SSH connection timed out | Instance may have rebooted; check AWS Console for new public IP |
