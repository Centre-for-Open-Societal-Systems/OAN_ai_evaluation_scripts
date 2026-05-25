# OmniASR Amharic — Fine-tuning

LoRA fine-tunes `facebook/omniASR-LLM-7B-v2` on Amharic ASR data
(WaxalNLP + shunyalabs + chappM), evaluates on FLEURS / chappM / ALFFA test
splits, and writes results comparable to the zero-shot benchmark.

The strategy and rationale live in [`../fine-tuning-strategy.md`](../fine-tuning-strategy.md).

## Files

| File | Purpose |
|------|---------|
| `Dockerfile.finetune` | Image with `omnilingual-asr` + `peft` + `accelerate` (mirrors benchmark image's fairseq2/CUDA stack) |
| `prepare_data.py` | Streams 3 datasets, resamples to 16 kHz, normalizes transcripts, dedupes vs FLEURS test, writes `manifest.tsv` |
| `train.py` | Loads OmniASR LLM_7B_v2, freezes encoder, attaches LoRA on the decoder, trains with bf16 + grad checkpointing |
| `evaluate.py` | Runs the LoRA-adapted model on FLEURS / chappM / ALFFA test splits → `eval_results.csv` |
| `run_finetune.sh` | Driver: build image → run container (prepare → train → evaluate) |
| `amharic_asr_normalizer.py` | Lightweight normalizer (homophones, NFC, Amharic full stop) |

## Requirements

- **GPU**: L40S 48 GB or A100 40 GB+ (Ampere or newer for bfloat16).
  **A10G 24 GB is empirically insufficient** for fine-tuning — see
  [`../fine-tuning-strategy.md`](../fine-tuning-strategy.md) "Why A10G 24 GB is NOT enough".
- **Instance**: AWS `g6e.2xlarge` (1× L40S 48 GB, 64 GB RAM) recommended
- **Disk**: ≥ 100 GB on the data volume (datasets ~40 GB + HF cache + WAVs + checkpoints)
- **HF_TOKEN**: required for some dataset configs (export before running)
- **Docker**: NVIDIA runtime configured

## How to run

### One-shot

```bash
# On the GPU instance, after uploading this directory:
cd ~/omniasr/finetuning
chmod +x run_finetune.sh
export HF_TOKEN=hf_...
sudo bash run_finetune.sh
```

### Step-by-step (debugging)

```bash
docker build -t omniasr-finetune -f Dockerfile.finetune .

# Just data prep
docker run --rm --gpus all -v /data/finetune:/data/finetune \
    -e HF_TOKEN omniasr-finetune \
    python3 /app/prepare_data.py --output_dir /data/finetune/data --max_samples 1000

# Just train (after data prep)
docker run --rm --gpus all --shm-size=16g -v /data/finetune:/data/finetune \
    omniasr-finetune \
    python3 /app/train.py --data_dir /data/finetune/data \
                          --output_dir /data/finetune/ckpt \
                          --epochs 1

# Just evaluate
docker run --rm --gpus all -v /data/finetune:/data/finetune \
    omniasr-finetune \
    python3 /app/evaluate.py --ckpt_dir /data/finetune/ckpt/final \
                             --output_dir /data/finetune/eval
```

## Output

| Path | Description |
|------|-------------|
| `/data/finetune/data/manifest.tsv` | `audio_path \t transcript \t lang_token \t source` |
| `/data/finetune/data/wavs/` | 16 kHz mono WAVs, named `<source>_<NNNNNNNN>.wav` |
| `/data/finetune/ckpt/step_<N>/` | Periodic adapter checkpoints |
| `/data/finetune/ckpt/final/` | Final LoRA adapter |
| `/data/finetune/ckpt/train_log.csv` | Per-step loss / lr / wallclock |
| `/data/finetune/eval/eval_results.csv` | Per-dataset WER / CER / latency / RTF |
| `/data/finetune/eval/eval_samples.csv` | Per-sample ref / pred / WER / CER |
| `/data/finetune/run.log` | Full container stdout |

## Quality targets (from strategy doc)

| Dataset | Baseline WER (zero-shot) | Target WER (post-FT) |
|---------|--------------------------|----------------------|
| shunyalabs | 0.0558 | < 0.04 |
| ALFFA test | 0.1479 | < 0.10 |
| chappM (test) | TBD | < 0.10 |
| FLEURS test | 0.5691 | < 0.30 |

## Known issues

| Issue | Fix |
|-------|-----|
| OOM during training on A10G 24 GB | Expected — switch to L40S 48 GB (`g6e.2xlarge`) or use FSDP on `g5.12xlarge` |
| `fairseq2 requires CUDA 12.8 build` | Image uses the variant wheel from `fair.pkg.atmeta.com/fairseq2/whl/pt2.6.0/cu124` (same as benchmark) |
| `omnilingual_asr` LoRA target names don't match | Adjust `_attach_lora` in `train.py` (target_modules list) — the package may evolve between versions |
| HF dataset auth error | Ensure `HF_TOKEN` is exported and has access to the gated configs |
| Long-tail audio clips OOM | `prepare_data.py` already caps clips at 30 s; lower `--batch_size` if still hitting OOM |
| Transcripts mismatch ref/pred surface | All comparisons go through `amharic_asr_normalizer.normalize_for_asr` — check that both sides are normalized |
