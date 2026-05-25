# F5-TTS Amharic Fine-Tuning — Full Technical Notes

## Overview

Fine-tuning the F5-TTS base model on Amharic speech to produce a natural-sounding Amharic TTS system. Training runs on an AWS EC2 A10G GPU instance, with results automatically synced to local after every 5-epoch block.

**Goal:** Improve MOS (naturalness) from the pretrained English baseline toward natural-sounding Amharic, observed across 20 epochs.

---

## Infrastructure

| Item | Detail |
|------|--------|
| GPU | AWS EC2 A10G (21.98 GB VRAM) |
| Disk (data volume) | 200 GB at `/data/models` (persistent, survives container restarts) |
| Disk (root) | 46 GB — do NOT write training data here |
| EC2 IP | 3.111.246.170 |
| SSH Key | `nwkey2.pem` (parent directory of `oan/`) |
| Container | Docker, image `f5tts-finetune` |
| Training log | `/data/models/finetune/train_shunyabdu.log` on EC2 |

---

## Model

**F5-TTS v1 Base** — a flow-matching Diffusion Transformer (DiT) TTS model.

- Architecture: DiT with 22 layers, 1024 dim, 16 heads, ~335M parameters
- Mel spec: vocos, 24kHz, 100 mel channels, hop_length=256
- Training objective: conditional flow matching (CFM)
- Has an EMA (Exponential Moving Average) model alongside the main model
- Starting point: official pretrained weights (`pretrained_model_1250000.safetensors`) — the 1.25M step English/Chinese base. **Not** the previous `amharic_cv` fine-tune checkpoint (that was trained on Common Voice which has different distribution).

**Why fresh start from pretrained base (not amharic_cv)?**
The `amharic_cv` checkpoint was fine-tuned on Common Voice Amharic, which introduces biases from that dataset's recording conditions. Starting fresh from the English/Chinese base with shunyalabs + chappM gives cleaner adaptation.

---

## Tokenizer

- Type: `custom` (not pinyin, not char)
- Vocab file: `/data/models/f5tts_data/vocab.txt`
- Vocab size: **326 characters** (Ethiopic script characters found in training data)
- The pretrained base uses 2,546 tokens (English/Chinese) — mismatch handled by `patch_f5tts.py`

---

## Dataset

### Training Data

| Dataset | HuggingFace ID | Split | Samples | Size | Role |
|---------|---------------|-------|---------|------|------|
| ShunyaLabs | `shunyalabs/amharic-speech-dataset` | train | 36,058 | ~13.5 GB | Primary |
| BDU (chappM) | `chappM/amharic-bdu-asr` | train | 32,901 | ~12 GB | Secondary |
| **Total** | | | **68,959** | **~25.5 GB** | |

**Why these two?** Both are contamination-free relative to the pretrained model. FLEURS, ALFFA, KYAGABA were all used in training MMS-TTS and OmniASR — using them for F5-TTS fine-tuning would make the evaluation metrics unreliable.

**Audio preprocessing:**
- Resampled to 16kHz mono WAV
- Duration filter: 0.5s – 30s (clips outside range discarded)
- Transcripts normalized via `amharic_tts_normalizer.py` (converts numbers, currency, dates to Amharic words)

### Evaluation Data (held-out, never used for training)

| Dataset | Split | Samples | Why |
|---------|-------|---------|-----|
| `google/fleurs (am_et)` | test | ~300 | Contaminated in pretrained models — clean eval signal |
| ALFFA_PUBLIC | test dir | ~359 | Independent academic corpus |
| `chappM/amharic-bdu-asr` | test | 3,139 | Held-out from same source as training |
| `shunyalabs` | test | 516 | Held-out from same source as training |

### Dataset Selection Rationale

**Why not use FLEURS or KYAGABA for training?**

The F5-TTS pretrained base model was trained on English + Chinese only — it has zero Amharic in pretraining, so there is no contamination risk at the model level. The concern is **evaluation integrity**:

- `google/fleurs (am_et)` **test split** and KYAGABA samples are used as held-out test sets in `run_evaluation()`. If those same samples appeared in training, WER/CER scores would be inflated and meaningless — the model would be evaluated on data it had already seen.
- The FLEURS **train split** (~1,000 samples) could technically be added to training without affecting eval, but it's too small to meaningfully improve a 68,959-sample dataset.
- KYAGABA/combined is an aggregation of existing datasets (shunyalabs + chappM + FLEURS) — adding it would just duplicate data already present in training.

**Why not use MMS (Facebook) instead of F5-TTS?**

MMS uses a VITS-based architecture (rule-guided acoustic model). It already supports Amharic out of the box, but sounds robotic by design — that's a ceiling of the architecture, not a training data problem. More fine-tuning won't make VITS-based models match human naturalness.

F5-TTS uses diffusion + conditional flow matching, which directly models human speech patterns. The robotic quality at early epochs (5–10) is temporary — the model hasn't yet learned Amharic prosody and rhythm. Naturalness improves meaningfully with more epochs, which is why training to 20 epochs is worthwhile.

---

## Data Pipeline

F5-TTS's `finetune_cli.py` does not accept raw WAV + CSV directly. It requires data preprocessed into HuggingFace Arrow format. The pipeline:

```
metadata.csv (audio_path|text)
        ↓
prep_f5tts_dataset()  [in train_and_eval.py]
        ↓
/app/F5-TTS/data/amharic_combined_custom/
    raw.arrow      ← HuggingFace ArrowWriter records
    duration.json  ← list of durations (seconds)
        ↓
finetune_cli.py loads via load_dataset('amharic_combined', 'custom')
```

The metadata.csv has **no header** (just `audio_path|text` rows). The conversion to Arrow is done by a custom `prep_f5tts_dataset()` function that reads duration via soundfile and skips pinyin conversion (not relevant for Amharic).

---

## Training Configuration

| Parameter | Value | Notes |
|-----------|-------|-------|
| Epochs total | 20 | Evaluated every 5 |
| Eval interval | Every 5 epochs | 4 checkpoints: epoch 5, 10, 15, 20 |
| Batch size per GPU | 8,000 mel frames | Reduced from 19,200 due to OOM on A10G |
| Batch size type | frame | Dynamic — packs clips to fill 8,000 frames |
| Max samples per batch | 64 | Cap on number of clips per batch |
| Learning rate | 1e-4 | |
| Warmup steps | 2,000 | |
| Grad accumulation | 1 | |
| Max grad norm | 1.0 | Gradient clipping |
| Steps per epoch | ~9,773 | At batch_size 8,000 with 68,959 samples |
| Speed | ~1.8 updates/sec | A10G with fp16 |
| Time per epoch | ~1.5 hours | |
| Time per 5-epoch block | ~7.5 hours training + eval | |
| Total estimated time | ~35–40 hours | |
| Save per updates | 2,000 | Intermediate checkpoints |
| Keep last N checkpoints | 2 | Saves disk space |
| Mixed precision | fp16 | Via accelerate |
| Logger | None | W&B disabled |

**Training entry point:** `finetune_cli.py` (NOT `train.py`)
- `train.py` uses Hydra config which has a different YAML schema — our generated YAML was incompatible
- `finetune_cli.py` accepts command-line args and is designed for fine-tuning use cases

**Training command (block 1):**
```bash
accelerate launch --mixed_precision=fp16 \
  /app/F5-TTS/src/f5_tts/train/finetune_cli.py \
  --exp_name F5TTS_v1_Base \
  --dataset_name amharic_combined \
  --tokenizer custom \
  --tokenizer_path /data/models/f5tts_data/vocab.txt \
  --epochs 5 \
  --batch_size_per_gpu 8000 \
  --batch_size_type frame \
  --max_samples 64 \
  --learning_rate 1e-4 \
  --num_warmup_updates 2000 \
  --save_per_updates 2000 \
  --keep_last_n_checkpoints 2 \
  --last_per_updates 2000 \
  --finetune \
  --pretrain /data/models/finetune/ckpts/amharic_cv/pretrained_model_1250000.safetensors
```
Subsequent blocks omit `--finetune --pretrain` (auto-resumes from `model_last.pt`).

---

## Checkpoint Structure

```
/app/F5-TTS/ckpts/amharic_combined/     ← finetune_cli.py writes here (ephemeral, inside container)
    model_last.pt                        ← always the latest checkpoint
    pretrained_model_1250000.safetensors ← copied from pretrained on first run

/data/models/finetune/ckpts/amharic_shunyabdu/  ← persistent volume (survives container restarts)
    epoch_5/
        model_last.pt
        vocab.txt
    epoch_10/
        model_last.pt
        vocab.txt
    ...
```

After each 5-epoch block, `save_epoch_checkpoint()` copies from the ephemeral container path to the persistent volume.

---

## Evaluation

After every 5 epochs, the saved checkpoint is evaluated across 4 held-out test sets. Evaluators are loaded **only during eval windows** — not during training — so GPU memory is fully available to the trainer.

### Metrics

| Metric | Tool | What it measures |
|--------|------|-----------------|
| MOS | UTMOS (`tarepan/SpeechMOS:v1.2.0`, `utmos22_strong`) | Naturalness / audio quality (1–5 scale) |
| WER | `b1n1yam/shook-medium-amharic-2k` (Whisper-based) | Word error rate of synthesised speech |
| CER | Same | Character error rate of synthesised speech |
| Latency | `time.perf_counter()` | Wall-clock time to synthesize one sample |
| RTF | Latency / reference audio duration | Real-time factor (< 1 = faster than real-time) |

**Why shook-medium for WER/CER?**
`b1n1yam/shook-medium-amharic-2k` gave the best results in the ASR benchmark across Amharic test sets. It's a Whisper-medium model fine-tuned on 2k hours of Amharic. Using the best ASR model to transcribe synthesized audio gives the most reliable intelligibility score.

**Eval flow:**
1. Load F5-TTS checkpoint
2. Take first sample from test set as speaker reference (voice cloning anchor)
3. Synthesize next 50 samples using that reference
4. Score each with UTMOS (MOS) and shook-medium (WER/CER)
5. Write per-sample CSV and per-epoch summary CSV
6. Free F5-TTS model from GPU
7. Continue to next dataset

### Output CSVs

| File | Content |
|------|---------|
| `loss_log.csv` | One row per logged training step: Epoch, Step, Loss, Grad_Norm |
| `eval_results.csv` | One row per dataset per epoch: MOS, WER, CER, Latency, RTF |
| `eval_samples.csv` | Per-sample detail: input text, ASR transcription, MOS, WER, CER |
| `epoch_progress.csv` | One row per epoch: all metrics averaged + per-dataset breakdown |

### Flag Files

After each evaluation, a flag file is written:
```
/data/models/finetune/epoch_5_complete.flag
/data/models/finetune/epoch_10_complete.flag
...
```
Contents: `epoch=5`, `timestamp=...`, `checkpoint=...`, `avg_mos=...`, `wer=...`, `cer=...`

These trigger the local `sync_results.sh` script to pull results.

---

## Local Sync

`sync_results.sh` runs locally (Git Bash, PID 4474) and polls EC2 every 5 minutes.

When a new `epoch_N_complete.flag` is detected:
1. Downloads `epoch_progress.csv`, `eval_results.csv`, `eval_samples.csv`, `loss_log.csv`
2. Downloads `epoch_N/model_last.pt` and `epoch_N/vocab.txt`
3. Downloads the flag file itself
4. Prints epoch summary

Results land in `oan/f5tts/results/`.

Monitor sync with:
```bash
cat C:/Users/dadsh/Downloads/oan/f5tts/sync_results.out
```

---

## Issues Encountered & Fixes

### 1. Wrong Training Entry Point (train.py vs finetune_cli.py)
**Error:** `AttributeError: 'str' object has no attribute 'backbone'`

**Cause:** We were calling `train.py` with a manually-written YAML. `train.py` uses Hydra and expects a deeply nested config struct (`model.backbone`, `model.arch`, `optim.epochs`, etc.). Our flat YAML like `model: F5TTS_v1` was parsed as a string, not a config object.

**Fix:** Switched to `finetune_cli.py` which accepts simple command-line args and is designed for fine-tuning.

---

### 2. Vocab Size Mismatch (Pretrained 2546 tokens → Amharic 326 tokens)
**Error:** `size mismatch for ema_model.transformer.text_embed.text_embed.weight: shape [2546, 512] vs [327, 512]`

**Cause:** The pretrained F5-TTS model has a text embedding for 2,546 tokens (English + Chinese characters). Our custom Amharic vocab has only 326 characters. `load_state_dict(strict=True)` (the default) refuses to load mismatched shapes.

**Fix:** Extended `patch_f5tts.py` to also patch `trainer.py` (previously only `utils_infer.py` was patched). Added `_load_state_dict_flexible()` which:
- Copies matching layers exactly
- For embedding tables with size mismatch in the first dimension: copies the first `min(src, dst)` rows, leaves the rest randomly initialized
- Applied to both `self.ema_model.load_state_dict(...)` and `self.accelerator.unwrap_model(self.model).load_state_dict(...)` calls (two occurrences in the else-branch for pretrained checkpoint loading)

---

### 3. CUDA Out of Memory (OOM)
**Error:** `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 76.00 MiB. GPU 0 has a total capacity of 21.98 GiB of which 68.44 MiB is free.`

**Cause:** `batch_size_per_gpu: 19200` mel frames was too large for the A10G. The model + EMA + optimizer states leave ~17–18 GB for activations, but 19,200 frames (equivalent to ~200 seconds of audio per batch) exceeded this.

**Fix:**
- Reduced `batch_size_per_gpu` from `19,200` → `8,000` mel frames
- Added `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce memory fragmentation

**Impact on training time:** More steps per epoch (~9,773 at batch 8,000 vs ~4,000 at batch 19,200), but similar wall-clock time since the A10G can handle the smaller batches efficiently.

---

### 4. MMS-1b-all Loaded Before Training (GPU Memory Waste)
**Issue:** MMS-1b-all (a 1B-parameter ASR model) was loaded at startup and kept in GPU memory throughout all training epochs. This occupied ~4–6 GB of VRAM during training.

**Fix:** Moved evaluator loading to be per-eval-window only:
```python
# Before each training block: no evaluators in memory
run_training_block(...)
save_epoch_checkpoint(...)
# After training: load → evaluate → free
evaluators = load_evaluators()
run_evaluation(...)
free_evaluators(evaluators)
gc.collect(); torch.cuda.empty_cache()
```

---

### 5. Wrong ASR Model for WER/CER
**Issue:** Initially used `facebook/mms-1b-all` for transcribing synthesized audio (WER/CER evaluation).

**Fix:** Switched to `b1n1yam/shook-medium-amharic-2k` (Whisper-medium fine-tuned on 2k hours of Amharic), which achieved better WER/CER in the ASR benchmark. Uses HuggingFace `pipeline` with `generate_kwargs={'language': 'am', 'task': 'transcribe'}`.

---

### 6. Resume Scan Too Slow (Streaming 68k Samples on Restart)
**Issue:** On container restart, `prepare_data.py`'s resume mode streamed through all 68,959 HuggingFace samples to check if each WAV already existed. This took 20–30 minutes even when all data was already on disk.

**Fix:** Added fast-path in `prepare_data.py`:
```python
if len(existing_files) >= 60000 and wav_count >= len(existing_files):
    print("Dataset already complete. Skipping streaming.")
    DATASETS_TO_PROCESS = []
```
If metadata.csv has ≥60,000 entries and matching WAV count, skip all streaming entirely.

---

### 7. `--logger null` Invalid Argument
**Error:** `argument --logger: invalid choice: 'null' (choose from None, 'wandb', 'tensorboard')`

**Cause:** Passed `--logger null` (string) but the argument expects Python `None` (no flag).

**Fix:** Removed `--logger` from the command entirely (defaults to `None`).

---

### 8. Data Format: metadata.csv has no header
**Issue:** `prepare_csv_wavs.py` (F5-TTS's built-in CSV converter) requires a header row `audio_file|text`. Our `prepare_data.py` writes rows without a header.

**Fix:** Bypassed `prepare_csv_wavs.py` entirely. Wrote a custom `prep_f5tts_dataset()` function that reads metadata.csv directly, gets durations via `soundfile.info()`, and writes Arrow format using HuggingFace's `ArrowWriter`. This also avoids the pinyin conversion that `prepare_csv_wavs.py` applies (irrelevant and potentially harmful for Amharic script).

---

### 9. Previous Training Crash (Historical)
The original `finetune.py` run (before this session) crashed at sample 34,142 with a `soundfile` write error. Likely wrote to root disk (46 GB) rather than `/data/models` (200 GB). Fixed by ensuring all output goes to `/data/models/f5tts_data/` in the new `prepare_data.py`.

---

## File Map

```
oan/f5tts/
├── Dockerfile.finetune        # Docker image: CUDA 12.4 + F5-TTS + deps
├── patch_f5tts.py             # Patches utils_infer.py AND trainer.py for vocab-size flexibility
├── prepare_data.py            # Downloads shunyalabs + chappM, resamples, normalizes, writes WAVs + metadata.csv
├── train_and_eval.py          # Orchestrator: Arrow prep → train 5 epochs → save checkpoint → evaluate → flag
├── F5TTS_amharic.yaml         # Reference config (not used in training — kept for documentation)
├── run_finetune.sh            # Uploads files to EC2, builds Docker, launches in background
├── sync_results.sh            # Local polling script: detects flag files, SCPs results from EC2
├── FINETUNE_NOTES.md          # This document
└── results/                   # Auto-populated by sync_results.sh
    ├── epoch_progress.csv
    ├── eval_results.csv
    ├── eval_samples.csv
    ├── loss_log.csv
    ├── epoch_5_complete.flag
    ├── epoch_5/
    │   ├── model_last.pt
    │   └── vocab.txt
    └── ...

oan/amharic_tts_normalizer.py  # Text normalization: numbers → Amharic words, currency, dates, units
```

---

## Monitoring

**Live training log (from local):**
```bash
ssh -i nwkey2.pem ec2-user@3.111.246.170 'tail -f /data/models/finetune/train_shunyabdu.log'
```

**Sync status:**
```bash
cat C:/Users/dadsh/Downloads/oan/f5tts/sync_results.out
```

**Manual one-time pull:**
```bash
bash C:/Users/dadsh/Downloads/oan/f5tts/sync_results.sh --once
```

**Check disk usage on EC2:**
```bash
ssh -i nwkey2.pem ec2-user@3.111.246.170 'df -h /data/models'
```

---

## Expected Training Timeline

| Milestone | ETA | What happens |
|-----------|-----|--------------|
| Epoch 5 complete | ~8 hours | Checkpoint saved, eval runs, results synced locally |
| Epoch 10 complete | ~16–18 hours | Second checkpoint + eval |
| Epoch 15 complete | ~25 hours | Third checkpoint + eval |
| Epoch 20 complete | ~35 hours | Final checkpoint + eval, script exits |

Epoch 5 MOS baseline expected to be slightly above the pretrained English model on Amharic (likely still low, ~1.5–2.5). MOS should rise measurably by epoch 10–15 as prosody and phoneme coverage improve.

---

## What to Look For in Results

**Loss curve (`loss_log.csv`):** Should decrease steadily from ~0.8–1.0 down toward 0.3–0.5 by epoch 20. Spikes are normal. Plateau or increase = problem.

**MOS (`epoch_progress.csv`, `Avg MOS` column):** Key metric. Should increase each block:
- Epoch 5: ~1.5–2.5 (basic phonemes)
- Epoch 10: ~2.5–3.0 (rhythm emerging)
- Epoch 15–20: ~3.0–3.5 (natural prosody)

**WER/CER:** Should decrease as the model learns to pronounce Amharic correctly. High WER early is expected (model still sounds garbled). By epoch 15+, should be noticeably lower.

**RTF:** Should stay stable (< 1.0 = real-time capable). F5-TTS inference with 32 NFE steps on A10G typically runs at ~0.3–0.5 RTF.

---

## Training Results & Data Ceiling

### Actual Results (two runs completed)

| Epoch | Run 1 LR=1e-4 MOS | Run 2 LR=5e-5 MOS | WER | CER |
|-------|-------------------|-------------------|-----|-----|
| 5 | 2.99 | — | 1.03 | 0.75 |
| 10 | **3.04** | — | 0.64 | 0.28 |
| 15 | 2.91 | 2.90 | 0.52 | 0.22 |
| 20 | 2.83 | (in progress) | 0.53 | 0.24 |

**Best checkpoint: epoch 10** (`results/epoch_10/model_last.pt`) — MOS peaked here then declined in both runs.

Run 2 resumed from epoch 10 with halved learning rate (5e-5) to test whether MOS degradation was a learning rate problem. Result: no improvement. MOS at epoch 15 was identical (2.90 vs 2.91). The issue is the data, not the LR.

### Why Further Fine-Tuning Is Blocked

All training data (ShunyaLabs 36k + BDU 32k = 68,959 samples) is **ASR-grade audio** — recorded for speech recognition, not text-to-speech:

- Speakers read text quickly to maximize recognition accuracy
- Flat, unexpressive delivery — no natural prosody
- Variable microphone and room quality
- The model learns to reproduce this distribution: the output sounds like ASR audio, not natural speech

Adding more ASR data (WaxalNLP 125k, FLEURS 2k, CommonVoice) won't change this — more of the same data type hits the same ceiling. MOS 3.04 is approximately the naturalness limit of ASR-grade Amharic audio.

### What Is Needed to Go Beyond MOS 3.04

**TTS-grade recordings** — the only path to higher MOS:

- 30–60 minutes minimum, single native Amharic speaker
- Quiet room (does not need a studio — a quiet office works)
- Slower, expressive reading pace (not rushed like ASR)
- Domain-specific vocabulary for the target application:
  - Numbers 1–10,000 read naturally (prices, quantities)
  - Livestock and crop names (cattle, sheep, teff, barley...)
  - Price-announcement phrases ("ዋጋው X ብር ነው", "ዛሬ ዋጋ...")

No open-source TTS-grade Amharic audio currently exists.

### Current Status

Epoch 10 checkpoint is the production candidate. Integration into oan-backend as an F5TTSProvider sidecar service is the next step. If custom TTS recordings become available in the future, re-train from the epoch 10 checkpoint with the new data added.
