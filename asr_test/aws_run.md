
# Amharic ASR Benchmark — AWS Run Guide

## Compatible Package Versions

| Package | Version | Notes |
|---------|---------|-------|
| **CUDA (base image)** | 12.4.0-devel | `nvidia/cuda:12.4.0-devel-ubuntu22.04` |
| **Python** | 3.10 | Ubuntu 22.04 default; best wheel availability |
| **PyTorch** | 2.6.0+cu124 | Must match CUDA 12.4; from `https://download.pytorch.org/whl/cu124` |
| **torchaudio** | 2.6.0+cu124 | Must match PyTorch version exactly |
| **fairseq2** | 0.5.2 | Must match PyTorch 2.6 + CUDA 12.4; installed with `--no-deps` |
| **fairseq2n** | 0.5.2 | Native lib for fairseq2; same version pin |
| **omnilingual-asr** | 0.2.0 | Installed with `--no-deps` to avoid pulling ancient datasets/pyarrow |
| **transformers** | <5 (e.g. 4.x) | v5+ has breaking huggingface_hub changes |
| **datasets** | 2.21.0 | Supports `trust_remote_code=True` for google/fleurs |
| **numpy** | >=1.24, <2 | v2 breaks several downstream packages |
| **pyarrow** | >=14 | Must be modern; old versions (<4) try to compile numpy from source |
| **tbb** (Intel oneTBB) | latest | Required by fairseq2; set `LD_LIBRARY_PATH` to its lib dir |
| **torchcodec** | **DO NOT INSTALL** | Incompatible with PyTorch 2.6; datasets falls back to soundfile |
| **jiwer** | latest | WER/CER computation |
| **librosa** | latest | Audio resampling |
| **soundfile** | latest | Audio I/O (used as datasets audio backend) |
| **accelerate** | latest | HuggingFace model loading |
| **sentencepiece** | latest | Required by seamless-m4t tokenizer |
| **protobuf** | latest | Required by sentencepiece |
| **polars** | >=1.29.0 | Required by omnilingual-asr |
| **kenlm** | latest | Required by omnilingual-asr |

### Known Incompatibilities

- `fairseq2 >= 0.6.0` requires PyTorch 2.8+ and CUDA 12.8 — do not use with cu124
- `torchcodec` latest requires PyTorch 2.7+ — breaks audio loading if installed with PyTorch 2.6
- `omnilingual-asr` declares dependency on `datasets==1.8` which pulls `pyarrow<4` and `numpy==1.19.4` (no wheels) — must install with `--no-deps`
- `transformers >= 5.3` is incompatible with `huggingface_hub >= 0.36` (fairseq2 0.7 pulls this)

## EC2 Instance Setup

### Prerequisites

- EC2 instance with GPU (e.g., `g4dn.xlarge` or `p3.2xlarge`)
- NVIDIA drivers installed
- Docker with NVIDIA Container Toolkit (`nvidia-docker`)
- SSH key: `nwkey2.pem`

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
scp -i nwkey2.pem Dockerfile run_docker.sh asr_test_automate.py ec2-user@<EC2_IP>:~/evaluation/
```

### Running the Benchmark

#### Option 1: Using run_docker.sh (recommended)

```bash
cd ~/evaluation
chmod +x run_docker.sh
sudo bash run_docker.sh
```

This will:
1. Build the Docker image `omni-asr-benchmark`
2. Run the container with GPU access (`--gpus all`)
3. Mount `/data/evaluation` as `/workspace` inside the container
4. Execute `asr_test_automate.py`

#### Option 2: Manual Docker commands

```bash
# Build
cd ~/evaluation
docker build -t omni-asr-benchmark .

# Run with GPU
docker run --rm \
    --gpus all \
    --shm-size=8g \
    -v /data/evaluation:/workspace \
    omni-asr-benchmark

# Or run interactively (for debugging)
docker run --rm -it \
    --gpus all \
    --shm-size=8g \
    -v /data/evaluation:/workspace \
    omni-asr-benchmark bash

# Inside the container, run manually:
python3 /app/asr_test_automate.py
```

#### Option 3: Run via SSH from local machine

```bash
ssh -i nwkey2.pem ec2-user@<EC2_IP> "cd ~/evaluation && sudo bash run_docker.sh"
```

### Output Files

Results are written to `/data/evaluation/` (mounted as `/workspace` in the container):

| File | Description |
|------|-------------|
| `asr_benchmark_results.csv` | Aggregate results: WER, CER, latency per model+dataset |
| `asr_benchmark_samples.csv` | Per-sample results: individual `ref` and `prediction` for each sample |

### Troubleshooting

| Error | Fix |
|-------|-----|
| `no space left on device` | Mount the 209GB volume and move Docker storage (see above) |
| `fairseq2 requires Intel oneTBB` | Ensure `tbb` is installed and `LD_LIBRARY_PATH` includes its lib dir |
| `Could not load libtorchcodec` | Uninstall `torchcodec` — let datasets use soundfile |
| `Dataset scripts are no longer supported` | Use `datasets==2.21.0` with `trust_remote_code=True` |
| `incompatible type for argument '_Py_HashDouble'` | numpy version too old; use `numpy>=1.24,<2` with pre-built wheels |
| SSH connection timed out | Instance may have rebooted; check AWS Console for new public IP |
| `fairseq2 requires CUDA 12.8 build` | Pin `fairseq2==0.5.2` for PyTorch 2.6/CUDA 12.4 |
