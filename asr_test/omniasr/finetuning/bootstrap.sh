#!/usr/bin/env bash
# OmniASR Fine-tuning — Instance Bootstrap (Amazon Linux 2)
#
# Prepares a fresh g6e.2xlarge (or similar) instance for OmniASR fine-tuning:
#   1. Format + mount the data volume at /data
#   2. Move Docker storage to /data (root is too small)
#   3. Add 16 GB swap on /data
#   4. Install NVIDIA drivers (DKMS) + CUDA libs
#   5. Install nvidia-container-toolkit so Docker can see the GPU
#   6. Sanity-check
#
# Usage (run on the instance, NOT locally):
#   chmod +x bootstrap.sh
#   sudo bash bootstrap.sh
#
# Idempotent: re-running is safe; steps that have already run are skipped.
# Reboot may be required after the first run if a new driver was installed —
# the script will tell you at the end.

set -euo pipefail

DATA_DEV="/dev/nvme1n1"          # second NVMe disk on g6e/g5 instances
DATA_MNT="/data"
SWAP_FILE="${DATA_MNT}/swapfile"
SWAP_SIZE_MB=16384               # 16 GB
DOCKER_DATA="${DATA_MNT}/docker"
NEED_REBOOT=0

log() { echo -e "\n=== $* ==="; }
warn() { echo -e "WARNING: $*" >&2; }

if [ "$(id -u)" -ne 0 ]; then
    echo "ERROR: run with sudo (this script needs root for mkfs / yum / systemctl)"
    exit 1
fi

# ── 1. Mount /data ────────────────────────────────────────────────────────────
log "Step 1/6: Mount data volume"

if mountpoint -q "$DATA_MNT"; then
    echo "  $DATA_MNT already mounted — skipping format/mount."
else
    if [ ! -b "$DATA_DEV" ]; then
        echo "ERROR: $DATA_DEV not found. lsblk output:"
        lsblk
        exit 1
    fi

    # Only mkfs if the device has no filesystem
    if blkid "$DATA_DEV" >/dev/null 2>&1; then
        echo "  $DATA_DEV already has a filesystem — skipping mkfs."
    else
        echo "  Formatting $DATA_DEV as ext4 (this wipes the device)..."
        mkfs.ext4 -F "$DATA_DEV"
    fi

    mkdir -p "$DATA_MNT"
    mount "$DATA_DEV" "$DATA_MNT"

    # Persist via fstab (use UUID so it survives device-name changes)
    UUID=$(blkid -s UUID -o value "$DATA_DEV")
    if ! grep -q "$UUID" /etc/fstab; then
        echo "UUID=$UUID  $DATA_MNT  ext4  defaults,nofail  0 2" >> /etc/fstab
        echo "  Added fstab entry for UUID=$UUID"
    fi
fi

mkdir -p "$DATA_MNT/finetune" "$DATA_MNT/finetune/hf_cache" "$DATA_MNT/docker"
chown -R ec2-user:ec2-user "$DATA_MNT/finetune"
df -h "$DATA_MNT"


# ── 2. Move Docker storage to /data ───────────────────────────────────────────
log "Step 2/6: Point Docker at $DOCKER_DATA"

if [ -L /var/lib/docker ] && [ "$(readlink /var/lib/docker)" = "$DOCKER_DATA" ]; then
    echo "  /var/lib/docker already symlinked to $DOCKER_DATA — skipping."
else
    systemctl stop docker || true
    if [ -d /var/lib/docker ] && [ ! -L /var/lib/docker ]; then
        # Move existing root-disk Docker contents to /data so we don't lose them
        if [ -n "$(ls -A /var/lib/docker 2>/dev/null)" ]; then
            echo "  Moving existing /var/lib/docker contents to $DOCKER_DATA ..."
            cp -a /var/lib/docker/. "$DOCKER_DATA/"
        fi
        rm -rf /var/lib/docker
    fi
    ln -sfn "$DOCKER_DATA" /var/lib/docker
    systemctl start docker
    echo "  Docker now stores data under $DOCKER_DATA"
fi


# ── 3. Swap ───────────────────────────────────────────────────────────────────
log "Step 3/6: Swap"

if swapon --show | grep -q "$SWAP_FILE"; then
    echo "  Swap already active at $SWAP_FILE — skipping."
else
    if [ ! -f "$SWAP_FILE" ]; then
        fallocate -l "${SWAP_SIZE_MB}M" "$SWAP_FILE" \
            || dd if=/dev/zero of="$SWAP_FILE" bs=1M count=$SWAP_SIZE_MB
        chmod 600 "$SWAP_FILE"
        mkswap "$SWAP_FILE"
    fi
    swapon "$SWAP_FILE"
    if ! grep -q "$SWAP_FILE" /etc/fstab; then
        echo "$SWAP_FILE  none  swap  sw  0 0" >> /etc/fstab
    fi
    echo "  Swap online (${SWAP_SIZE_MB} MB)"
fi
free -h


# ── 4. NVIDIA driver ──────────────────────────────────────────────────────────
log "Step 4/6: NVIDIA driver"

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    echo "  NVIDIA driver already installed:"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
    echo "  Installing build deps + NVIDIA driver via NVIDIA's CUDA repo..."
    yum install -y gcc make wget kernel-devel-"$(uname -r)" kernel-headers-"$(uname -r)" || {
        warn "kernel-devel-$(uname -r) not in repo — this often means the running kernel"
        warn "is older than what the repo carries. Run 'sudo yum update -y && sudo reboot'"
        warn "first, then re-run bootstrap.sh."
        exit 1
    }

    # NVIDIA CUDA repo for RHEL 7 / Amazon Linux 2
    REPO=/etc/yum.repos.d/cuda-rhel7.repo
    if [ ! -f "$REPO" ]; then
        wget -qO "$REPO" \
          https://developer.download.nvidia.com/compute/cuda/repos/rhel7/x86_64/cuda-rhel7.repo
    fi

    yum clean all >/dev/null
    # The DKMS module rebuilds against the running kernel
    yum install -y nvidia-driver-latest-dkms cuda-drivers
    NEED_REBOOT=1
    echo "  Driver installed. A reboot is required before the GPU is visible."
fi


# ── 5. nvidia-container-toolkit (Docker GPU runtime) ──────────────────────────
log "Step 5/6: nvidia-container-toolkit"

if [ -f /etc/docker/daemon.json ] && grep -q '"nvidia"' /etc/docker/daemon.json; then
    echo "  nvidia runtime already configured in Docker — skipping."
else
    REPO=/etc/yum.repos.d/nvidia-container-toolkit.repo
    if [ ! -f "$REPO" ]; then
        # Amazon Linux 2 maps to centos7 for libnvidia-container's repo
        curl -sL https://nvidia.github.io/libnvidia-container/centos7/libnvidia-container.repo \
            -o "$REPO"
    fi
    yum install -y nvidia-container-toolkit
    nvidia-ctk runtime configure --runtime=docker
    systemctl restart docker
    echo "  Docker nvidia runtime configured."
fi


# ── 6. Sanity check ───────────────────────────────────────────────────────────
log "Step 6/6: Sanity check"

if [ "$NEED_REBOOT" -eq 1 ]; then
    echo ""
    echo "============================================================"
    echo "  REBOOT REQUIRED before the NVIDIA driver loads."
    echo "  After reboot, re-run this script to verify the GPU shows up,"
    echo "  then run: cd ~/omniasr/finetuning && sudo bash run_finetune.sh"
    echo "============================================================"
    echo ""
    echo "  Suggested:  sudo reboot"
else
    echo "  Host nvidia-smi:"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
    echo ""
    echo "  Docker GPU access:"
    if docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi -L 2>/dev/null; then
        echo ""
        echo "  ✅ All set. Run:  cd ~/omniasr/finetuning && sudo bash run_finetune.sh"
    else
        warn "Docker could not see the GPU. Check 'systemctl status docker' and 'nvidia-smi'."
    fi
fi
