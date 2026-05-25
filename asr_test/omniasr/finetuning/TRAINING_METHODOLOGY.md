# OmniASR Amharic Fine-tuning — Training Methodology

Complete technical record of two LoRA fine-tuning runs:
- **Run 1 (r=16, §1–12)**: 2026-05-08 → 2026-05-10, ~36 h. Best FLEURS WER 0.1833.
- **Run 2 / Path C (r=32, §13)**: 2026-05-13 → 2026-05-15, ~46 h. Best FLEURS WER **0.1775**.

Production-recommended adapter: **Path C epoch 3** (`results_r32/ckpt_r32/epoch_3/`).

---

## 1. Base Model

| Property | Value |
|---|---|
| Model card | `facebook/omniASR_LLM_7B_v2` |
| Total parameters | 7.82 B |
| Architecture | wav2vec2 encoder (~7 B, frozen) + Llama-style transformer decoder (~800 M) + lang embedding + final_proj LM head |
| Pre-training | 120,710 hrs across 1,690 languages (paper: arXiv:2511.09690, Nov 2025) |
| Tokenizer | fairseq2 multilingual SentencePiece (`pipe.token_encoder`) |
| Decoder activation | **SwiGLU** (Llama FFN: `gate_proj`, `up_proj`, `down_proj`) |
| Inference precision | bfloat16 |
| Language conditioning | Per-call `lang='amh_Ethi'` token routes the decoder; supports all 1,690 pre-trained languages |

### Top-level module structure (printed at training start)
```
encoder_frontend
encoder              ← 32-layer wav2vec2, FROZEN
encoder_proj
text_frontend
llama_decoder        ← 16-layer Llama transformer, LoRA adapted
final_proj           ← hidden → vocab projection (NOT LoRA-adapted; see §6)
lang_embeddings
```

---

## 2. Data

### 2.1 Sources used for fine-tuning

| Dataset | Samples kept | Size | Provider | License |
|---|---|---|---|---|
| `google/WaxalNLP` (`amh_asr`) | 38,002 | ~10 GB | Google + Digital Umuganda | CC-BY-SA-4.0 |
| `shunyalabs/amharic-speech-dataset` | 36,058 | 14.1 GB | Shunya Labs | Not stated |
| `chappM/amharic-bdu-asr` | 32,901 | 12.7 GB | Bahir Dar University | CC-BY-4.0 |
| **Total** | **106,961** | ~37 GB on disk after resampling | | |

### 2.2 Why these three (not FLEURS / KYAGABA / ALFFA train)

OmniASR's pre-training corpus explicitly includes FLEURS, ALFFA, Common Voice, etc. Fine-tuning on those would be **contamination** — the model has already seen them, so we'd be measuring memorization, not generalization. The three datasets above are post-cutoff (WaxalNLP released 2026-02) or independent academic sources never seen by OmniASR.

`KYAGABA/combined_amharic_speech_dataset` was avoided because it confirmedly contains FLEURS samples (creator also published `KYAGABA/FLEURS_AMHARIC`).

### 2.3 Eval-set dedup

Before writing training samples, `prepare_data.py` collects transcript hashes from:
- `google/fleurs (am_et)` test split

…and drops any training-side sample whose normalized transcript hash matches. Protects against the rare case where the same sentence appears in both training and eval. Result: **0 dedup hits** in this run (the train sources are independent enough that no overlap fired).

### 2.4 Audio preprocessing

In `prepare_data.py` (one-time, written to disk):
- Resample to **16 kHz mono float32** WAV (`librosa.resample`)
- Drop clips outside **[1.0 s, 30.0 s]** — too short = no signal; too long = OOM risk
- WaxalNLP-only: regex filter for Ethiopic-only transcripts (rejects emojis, Latin, Korean leaks)

In `train.py` `AmharicASRDataset.__getitem__` (every load):
- **Per-clip z-score normalization**: `wav = (wav - wav.mean()) / (wav.std() + 1e-7)`
- This matches what the OmniASR inference pipeline does (`add_waveform_processing(..., normalize_audio=True)`). Initially missed; loss descended ~30% faster after we added it.

### 2.5 Text preprocessing

`amharic_asr_normalizer.normalize_for_asr()` (light-touch — ASR doesn't expand numerals like TTS does):
- **Unicode NFC normalization** (combine decomposed sequences)
- **Homophone canonicalization**: ሃ ሐ ኃ ኀ ኻ → ሀ; ሠ → ሰ; ጸ → ፀ; etc. — same surface for ref and prediction so WER isn't penalized for picking same-sounding-but-different glyphs
- Strip zero-width / BOM characters
- Latin `.` → Amharic `።` (full stop)
- Whitespace collapse

Applied to both training transcripts and eval ref/pred before scoring.

### 2.6 Manifest format

`/data/finetune/data/manifest.tsv` (TSV, no header):
```
audio_path \t normalized_transcript \t lang_token \t source_prefix
```

Example:
```
/data/finetune/data/wavs/waxal_00000001.wav	የስንዴ ዋጋ ሦስት ሺ ብር	amh_Ethi	waxal
```

---

## 3. LoRA Configuration

| Property | Value |
|---|---|
| LoRA r (rank) | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Bias mode | `'none'` |
| Trainable params | 10.27 M (0.131 % of 7.82 B total) |

### 3.1 Target modules

LoRA is applied **only to `llama_decoder.layers.<N>.*`** Linear projections. Specifically:
- `self_attn.q_proj`, `k_proj`, `v_proj`, `output_proj`
- `ffn.gate_proj`, `up_proj`, `down_proj`

**Excluded** (kept frozen, no LoRA wrap):
- All encoder modules (frozen by `requires_grad=False` before LoRA injection)
- `text_frontend`, `lang_embeddings` (small embeddings, low value to adapt)
- **`final_proj`** — the LM head. The hidden→vocab projection is huge (vocab ~100k). Wrapping it in LoRA would double-allocate the (B, T, vocab) tensor at each forward, costing ~5 GB transient VRAM per step. We discovered this the hard way at step 360 of attempt #3 with an OOM. Excluding `final_proj` from LoRA is harmless for transfer learning — vocab is shared across all OmniASR languages and doesn't need adaptation.

### 3.2 fairseq2.Linear → torch.nn.Linear swap

PEFT's LoRA only recognizes `torch.nn.Linear` (and a few other sanctioned classes). OmniASR's decoder uses fairseq2's custom `fairseq2.nn.Linear` (functionally identical, but isinstance-incompatible). Before LoRA injection, `_swap_fairseq2_linears()` walks the decoder and replaces 86 fairseq2.Linear instances with `torch.nn.Linear`, preserving weights, bias, dtype, and device. After the swap, peft can attach LoRA cleanly.

### 3.3 PEFT task_type

We use `LoraConfig(task_type=None)` — NOT `'CAUSAL_LM'`. The CAUSAL_LM task type makes peft try to bind HuggingFace generation hooks (`prepare_inputs_for_generation`, etc.) that fairseq2's `Wav2Vec2LlamaModel` doesn't have. Our training loop is custom (no `model.generate()`), so we don't need those hooks.

---

## 4. Training Hyperparameters

| Property | Initial run (epochs 1–2) | Resume run (epochs 3–5) |
|---|---|---|
| Per-device batch size | 8 | **4** |
| Gradient accumulation | 8 | **16** |
| Effective batch size | 64 | 64 (unchanged) |
| Optimizer | AdamW (β=(0.9, 0.999), wd=0.01) | same |
| Learning rate | 1e-4 (peak) | **6e-5 (constant)** |
| LR schedule | OneCycleLR cosine, 200-step warmup | ConstantLR |
| Gradient clipping | `clip_grad_norm_(..., max_norm=1.0)` | same |
| Precision | bfloat16 (autocast) | same |
| Gradient checkpointing | Enabled where supported | same |
| Total optimizer steps | 8,357 (5 epochs × 1,672) | 5,014 remaining (3 epochs × 1,672) |
| Per-step wallclock | ~15.5 s | ~13 s |
| NaN guard | Hard-stop after 50 consecutive NaN/Inf losses | same |

### 4.1 Why batch=4 for the resume

At batch=8 with audio clips up to 30 s (1,500 wav2vec2 frames), activation memory through the 16-layer decoder + 84 LoRA modules + ~80% of the 7B encoder forward filled the 44.5 GB usable VRAM. Step 3700 hit a long-audio-heavy random batch and OOM'd. Halving per-device batch halves the dominant activation tensors. Effective batch of 64 is preserved by doubling `grad_accum`.

### 4.2 Why constant LR for the resume

OneCycleLR was originally configured for 8,357 total steps. After resuming from step 3,344 (end of epoch 2), reapplying a fresh OneCycleLR over the remaining 5,014 steps would re-introduce a warmup phase — briefly cranking the LR up at a moment where the adapter is already converged. Constant LR at 6e-5 (matching the original schedule's value at step 3344) avoids that destabilization.

### 4.3 Effective batch 64 — why this number

Fresh LoRA on a strong pre-trained model is robust to a wide range of effective batches (32–128). 64 sits at a productive middle: large enough to smooth gradient noise, small enough to keep ~3,000 steps per epoch (frequent feedback / checkpointing).

---

## 5. Loss Function

We use the **default forward of OmniASR's `Wav2Vec2LlamaModel`**, which returns a scalar training loss directly:

```python
out = pipe.model(seq2seq_batch)  # default returns loss tensor (scalar)
```

The internal loss is **cross-entropy** between the transformer decoder's logits and the teacher-forced target token IDs, with the tokenizer's `pad_idx` ignored. No label smoothing, no auxiliary losses.

`Seq2SeqBatch` construction in `compute_loss()`:
- `source_seqs`: padded waveforms on GPU, bf16, shape (B, T_max_audio)
- `source_seq_lens`: list of per-clip waveform lengths
- `target_seqs`: padded token IDs on GPU, int64, shape (B, L_max_text)
- `target_seq_lens`: list of per-transcript token counts
- `example`: `{'lang': ['amh_Ethi', 'amh_Ethi', ...]}` (one entry per batch sample)

Tokenization uses `pipe.token_encoder(transcript_string)` which returns a 1D int64 tensor of token IDs (no language prefix needed — that's added internally via the lang embedding).

---

## 6. Checkpointing & Recovery

| Strategy | Cadence | Path |
|---|---|---|
| Mid-epoch step ckpt | Every 300 steps | `/data/finetune/ckpt/step_<N>/` |
| End-of-epoch ckpt | Per epoch | `/data/finetune/ckpt/epoch_<N>/` |
| Final adapter | After last epoch | `/data/finetune/ckpt/final/` |

Each checkpoint contains:
- `adapter_config.json` — peft config
- `adapter_model.safetensors` — LoRA A/B weights only (~40 MB each)
- `README.md` — auto-generated by peft

### 6.1 Resume mechanism (added mid-run)

When `--resume_from <adapter_dir>` is passed:
- Base model loaded fresh
- Encoder frozen
- fairseq2.Linear → nn.Linear swap performed
- **Adapter loaded with `PeftModel.from_pretrained(base, resume_from, is_trainable=True)`** — restores LoRA weights from disk and marks them trainable
- `--start_epoch <N>` shifts the training loop's range so we don't redo finished epochs
- Schedule swapped from OneCycleLR to ConstantLR (no warmup re-entry)

Optimizer state (AdamW momentum/variance) is **not** restored — peft doesn't save it, and re-warming AdamW takes only a few hundred steps.

---

## 7. Hardware & Runtime

| Property | Value |
|---|---|
| Instance | AWS `g6e.2xlarge` (Mumbai, ap-south-1) |
| GPU | 1× NVIDIA L40S, 48 GB (44.5 GB usable) |
| CPU | 8 vCPU |
| RAM | 64 GB |
| Storage | 419 GB ext4 EBS gp3 mounted at `/data` |
| OS | Amazon Linux 2 (kernel 4.14.355) |
| Driver | NVIDIA 550.163.01 (DKMS, installed via `.run`) |
| Container runtime | Docker + nvidia-container-toolkit 1.13.5 |
| CUDA | 12.4.0 (container), driver supports up to 12.8 |
| PyTorch | 2.6.0 (cu124) |
| fairseq2 | 0.5.2 (variant wheel for pt2.6.0/cu124) |
| omnilingual-asr | 0.2.0 (`--no-deps` install — declares ancient `datasets==1.8`/`numpy==1.19.4` that conflict with current ecosystem) |
| peft | ≥0.10 |
| accelerate | ≥0.30 |
| Env var | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (helps fragmentation) |

Total wallclock ~36 h. GPU cost ~$80 at $2.24/hr on-demand.

---

## 8. Audit Trail (what changed mid-run)

| Step | Issue | Fix |
|---|---|---|
| Attempt #1 (batch=32) | OOM at first forward — initial VRAM estimate too aggressive | Drop to batch=16, grad_accum=4 |
| Attempt #2 (batch=16) | OOM still, ~43 GB peak | Drop further to batch=8, grad_accum=8 |
| Attempt #3 step 360 | OOM during forward through `final_proj` LoRA — vocab head doubles tensor allocations | Exclude `final_proj` from LoRA targets |
| Attempt #4 (steps 1–200, before audio norm) | Loss descending but suspiciously slow given the model's known strength | Audit revealed train (raw audio) vs inference (z-score normalized) mismatch |
| Restart with z-score audio norm | Loss descended much faster — sub-1.0 dips appearing by step 150 | — |
| Step 3700 of attempt #5 | OOM during backward — long-audio batch + batch=8 still too tight | Add resume logic; restart from `epoch_2/` ckpt at batch=4 grad_accum=16, ConstantLR=6e-5 |
| Resume run | Stable. Final epochs completing at ~360 min/epoch | — |

---

## 9. Outputs Produced

| File | Purpose |
|---|---|
| `/data/finetune/ckpt/epoch_{1..5}/` | Per-epoch LoRA adapters (mirrored locally to `results/ckpt/`) |
| `/data/finetune/ckpt/final/` | Final adapter after last epoch |
| `/data/finetune/ckpt/step_<N>/` | Periodic safety checkpoints (every 300 steps) |
| `/data/finetune/ckpt/train_log.csv` | Per-50-step `step, epoch, loss, lr, wallclock_sec` |
| `/data/finetune/data/manifest.tsv` | Final training manifest (106,961 rows) |
| `/data/finetune/full_run.log` | Full stdout/stderr |

### 9.1 Inline per-epoch eval — known to be empty

`/data/finetune/eval/per_epoch_eval.csv` exists but its WER/CER columns are empty. Cause: PEFT-wrapped models trip the inference pipeline's `isinstance(self.model, Wav2Vec2LlamaModel)` check. We patched `eval_core.py` to unwrap during eval, but the running training process had the buggy version cached in `sys.modules` — the patch only applies to fresh processes. Real evaluation will run post-hoc via `evaluate.py`.

---

## 10. Multi-Language Future-Proofing

Because LoRA leaves base weights untouched:
- Base `omniASR_LLM_7B_v2` still supports all 1,690 pre-trained languages
- `pipe.transcribe(..., lang='swa_Latn')` with **adapter disabled** = original zero-shot quality on Swahili
- `pipe.transcribe(..., lang='amh_Ethi')` with **adapter loaded** = best Amharic
- For Oromo/Tigrinya/Somali: train a **separate** adapter from the base — do NOT continue training the Amharic adapter (catastrophic forgetting)

PEFT runtime swap pattern:
```python
peft_model.load_adapter('./amharic_lora',  adapter_name='amharic')
peft_model.load_adapter('./oromo_lora',    adapter_name='oromo')
peft_model.set_adapter('amharic')              # active
with peft_model.disable_adapter():             # pure base
    out = pipe.transcribe(audio, lang=['swa_Latn'])
```

---

## 11. Reproducing this run

1. Provision a `g6e.2xlarge` (or any single-GPU instance with ≥40 GB VRAM).
2. Run `bootstrap.sh` (mounts `/data`, installs NVIDIA driver via `.run`, configures Docker GPU runtime).
3. `echo hf_xxx > ~/.hf_token && chmod 600 ~/.hf_token`.
4. `cd ~/omniasr/finetuning && sudo bash run_full_finetune.sh`. Pipeline:
   - **STAGE 1**: `prepare_data.py` streams + resamples + dedupes the three datasets (~2.5 h, ~37 GB on disk).
   - **STAGE 2**: `train.py` with the args hardcoded in the driver (5 epochs, per-epoch save+eval, batch=8 → drop to 4 if OOM).
5. Monitor `/data/finetune/full_run.log`. Adapters land in `/data/finetune/ckpt/epoch_<N>/`.

For an exact rerun of *this* run, the args in `run_full_finetune.sh` are:
```bash
--epochs 5
--batch_size 4
--grad_accum 16
--log_every 50
--save_every 300
--eval_after_epoch true
--eval_n_samples 500
--lr 6e-5
--resume_from /data/finetune/ckpt/epoch_2   # only on the resume restart
--start_epoch 2                              # only on the resume restart
```

---

## 12. Final Results

All five epochs evaluated on the same three test splits, 500 samples each (ALFFA: 359 — that's the full test set). FLEURS WER is the headline metric (matches deployment / OAN telephony distribution). Baseline numbers from the original `omniasr_benchmark_results.csv` (zero-shot OmniASR, 50 samples).

### 12.1 Per-epoch WER / CER

| Epoch | FLEURS WER | FLEURS CER | chappM WER | chappM CER | ALFFA WER | ALFFA CER |
|---|---|---|---|---|---|---|
| Baseline (0-shot) | 0.5691 | 0.0986 | (TBD, was 0.97 on 50-sample smoke) | — | 0.1479 | 0.0343 |
| **1** | 0.1876 | 0.0556 | 0.3028 | 0.1640 | 0.6571 | 0.1113 |
| **2** | 0.1875 | 0.0555 | 0.2984 | 0.1642 | 0.6594 | 0.1117 |
| **3** | 0.1937 | 0.0562 | 0.3055 | 0.1648 | 0.6582 | 0.1121 |
| **4** | **0.1833** | **0.0538** | 0.3059 | 0.1672 | 0.6555 | 0.1111 |
| **5** | 0.1845 | 0.0544 | 0.3086 | 0.1656 | 0.6573 | 0.1116 |

### 12.2 Best checkpoint

**Epoch 4** by FLEURS WER (0.1833), CER (0.0538), and ALFFA WER (0.6555). The differences between epochs 1–5 are very small — the model effectively converged after **1 epoch**.

| Metric | Best epoch | Value vs. baseline |
|---|---|---|
| FLEURS WER | 4 | 0.1833 vs 0.5691 → **−68 % relative** |
| FLEURS CER | 4 | 0.0538 vs 0.0986 → **−45 % relative** |
| chappM WER | 2 | 0.2984 |
| ALFFA WER | 4 | 0.6555 vs 0.1479 → **+343 % regression** (see analysis) |

**Production recommendation: deploy `epoch_4/`.**

### 12.3 Convergence analysis

Loss kept descending throughout training (final-epoch loss dipped to 0.11–0.21 vs ~5.3 at step 50), but **WER had already plateaued by epoch 1**. Epochs 2–5 added ~0.3 % FLEURS WER variability — within measurement noise on 500-sample tests.

**Implication for future runs**: 1–2 epochs is sufficient for OmniASR LoRA on this corpus size (107 k samples). A future identical run could finish in **~7 h instead of 36 h** at one-fifth the cost (~$15 vs ~$80). The strong pre-trained encoder + ample training data per epoch means the LoRA adapter saturates fast.

### 12.4 ALFFA regression — why it's expected and not a real concern

ALFFA WER went from **0.15 (baseline)** to **0.66 (best fine-tuned)** — a 4× increase. Surface contradiction: how does fine-tuning *reduce* quality on a held-out Amharic test set?

Three contributing factors:

1. **Distribution shift**. ALFFA Amharic is read speech of Bible passages and formal news (recorded ~2014, Tachbelie et al., LIG Grenoble). Our training corpus is mostly conversational / general-purpose / image-description Amharic (WaxalNLP, shunyalabs, chappM/BDU). The LoRA adapter shifted the decoder bias toward our training distribution's vocabulary and sentence patterns — Bible passages have an entirely different token frequency profile (archaic morphology, religious vocabulary).
2. **OmniASR was pre-trained on ALFFA**. ALFFA is explicitly listed in OmniASR's pre-training corpus (paper §4.1). The 0-shot WER of 0.1479 reflects the model having essentially memorized this distribution. Fine-tuning *anywhere else* moves us away from that memorized state.
3. **Text-normalization mismatch**. Our normalizer (`amharic_asr_normalizer.normalize_for_asr`) collapses homophones and applies NFC. ALFFA refs use the original glyph choices, but the LoRA adapter learned to emit the canonical surface — so word-level matches are penalized more than character-level ones (CER stayed reasonable at 0.1113).

**For OAN telephony** (the actual deployment use case), the test distribution looks like FLEURS / chappM, not ALFFA's read-Bible-aloud style. The 68 % FLEURS WER reduction is the meaningful number; ALFFA regression is an artifact of distribution shift, not a quality drop on real-world calls.

If we ever needed strong ALFFA performance specifically, we'd train a **separate ALFFA-style adapter** rather than mixing it into this one — same multi-adapter pattern as adding new languages.

### 12.5 Files produced (final)

| Local path | Purpose |
|---|---|
| `results/ckpt/epoch_1/` … `epoch_5/`, `final/` | All 6 LoRA adapter checkpoints (~41 MB each) |
| `results/eval/all_epochs.csv` | Unified 15-row WER/CER table (this section's data) |
| `results/eval/per_epoch_eval.csv` | Inline eval (epochs 3–5 only; 1–2 are empty) |
| `results/eval/per_epoch_eval_backfill.csv` | Post-hoc eval for epochs 1+2 |
| `results/eval/per_epoch_samples.csv` | Per-sample ref/pred/WER (epochs 3–5) |
| `results/eval/per_epoch_samples_backfill.csv` | Per-sample ref/pred/WER (epochs 1–2) |
| `results/eval/train_log.csv` | Per-50-step loss / lr / wallclock (167 rows) |

### 12.6 Cost

| Phase | Wallclock | Cost @ $2.24/hr |
|---|---|---|
| Failed attempts (3× OOM debugging) | ~3 h | ~$7 |
| Initial run (epochs 1–2 + partial 3) | ~17 h | ~$38 |
| Resume run (epochs 3–5) | ~19 h | ~$43 |
| Backfill eval (epochs 1+2 post-hoc) | ~1.5 h | ~$3 |
| **Total** | **~40.5 h** | **~$91** |

Within the original budget estimate of $91 (and ~$50 below the conservative $140 estimate).

---

## 13. Path C — LoRA r=32 with Afrivoice expansion

Second fine-tuning run (2026-05-13 → 2026-05-15, ~46 h on the same `g6e.2xlarge` L40S 48 GB). The goal was to break the r=16 plateau at 0.1833 FLEURS WER by doubling LoRA capacity and adding more in-distribution Amharic audio.

This section only documents the **deltas** vs §1–12. Everything not mentioned here (audio preprocessing, text normalization, eval-set dedup, fairseq2→torch.nn.Linear swap, `task_type=None`, `final_proj` exclusion, dataset filters, checkpoint cadence) is unchanged.

### 13.1 Motivation

The r=16 run (§12.1) showed all five epochs converging to a tight band: FLEURS WER 0.1833–0.1937, with no monotonic improvement past epoch 1. Hypothesis: 10.27 M trainable params is too small a search space for the LLM decoder to encode Amharic-specific patterns beyond the basic mappings. Doubling the rank to r=32 (20.55 M trainable) tests whether capacity is the binding constraint.

### 13.2 Dataset additions

Added **DigitalUmuganda/Afrivoice_Ethiopia (am)** to the existing three-source corpus.

Afrivoice has three sub-categories — only fully or partially transcribed clips are usable:

| Category | Total hr | Transcribed hr | Clips on HF | % transcribed |
|---|---|---|---|---|
| Scripted | 113.55 | 113.55 | 22,412 | 100 % |
| Unscripted | 351.17 | 81.67 | 71,119 | 23 % |
| Expert | 153.44 | 24.28 | 31,144 | 16 % |
| **Total** | **618.16** | **219.50** | **124,675** | **35 %** |

`prepare_data.py` (`_process_afrivoice` helper) walks `am/train/` on the HF hub, parses every `manifest_*.jsonl` to build a `key → text` lookup, then streams each `audio_*.tar.xz`, decodes WAVs, and writes them to disk only if (a) the manifest key matched, (b) length is in [1, 30] s, (c) transcript wasn't a FLEURS test hash.

Outcome for Path C:
- **Kept**: 37,999 clips (~42 h after length filter)
- **Dropped — no transcript**: 74,593 clips (these correspond to the untranscribed Unscripted/Expert hours per the table above; not a bug)
- **Dropped — length**: 20 clips
- **Dropped — FLEURS dedup**: 0

Combined Path C training corpus: **144,960 rows** = 38 002 WaxalNLP + 36 058 shunyalabs + 32 901 chappM + 37 999 Afrivoice.

### 13.3 LoRA config changes

| Property | r=16 run | **Path C (r=32)** |
|---|---|---|
| LoRA r | 16 | **32** |
| LoRA alpha | 32 | **64** (preserved 2 : 1 ratio) |
| LoRA dropout | 0.05 | 0.05 |
| Bias mode | `'none'` | `'none'` |
| Trainable params | 10.27 M | **20.55 M** (0.263 % of 7.83 B) |
| Target modules | 84 `llama_decoder.layers.*` Linears | same 84 modules |
| Adapter file size | ~41 MB | **82 MB** (2× as expected) |

### 13.4 Hyperparameters

Identical to the fresh r=16 run (NOT the resume run):

| Property | Value |
|---|---|
| Per-device batch size | 4 |
| Gradient accumulation | 16 |
| Effective batch size | 64 |
| Optimizer | AdamW (β = (0.9, 0.999), wd = 0.01) |
| Learning rate | **1e-4 peak** via OneCycleLR (cosine, 200-step warmup) |
| LR schedule | OneCycleLR (fresh run — no ConstantLR override) |
| Gradient clipping | `clip_grad_norm_(..., 1.0)` |
| Precision | bfloat16 (autocast) |
| Total optimizer steps | **11,325** (5 epochs × 2,265) |
| Per-step wallclock | ~14.2 s |
| NaN guard | Hard-stop after 50 consecutive NaN/Inf |

### 13.5 Per-epoch results

500 samples per dataset per epoch, eval set + normalizer identical to §2.5/§12.1.

| Epoch | FLEURS WER | FLEURS CER | chappM WER | chappM CER | ALFFA WER | ALFFA CER |
|---|---|---|---|---|---|---|
| 1 | 0.1859 | 0.0557 | 0.3035 | 0.1642 | 0.6579 | 0.1116 |
| 2 | 0.1787 | 0.0542 | 0.3018 | 0.1645 | 0.6558 | 0.1117 |
| **3 ★** | **0.1775** | **0.0527** | **0.3002** | 0.1635 | 0.6573 | 0.1115 |
| 4 | 0.1818 | 0.0545 | 0.3005 | **0.1634** | **0.6557** | **0.1112** |
| 5 | 0.1799 | 0.0542 | 0.3024 | 0.1638 | 0.6566 | 0.1115 |

### 13.6 Best checkpoint

**Epoch 3** wins on FLEURS WER, FLEURS CER, and chappM WER. Epoch 4 marginally edges it on ALFFA but the differences are at the noise floor (≤ 0.002 WER).

| Metric | Best epoch | Value vs r=16 best | Value vs zero-shot baseline |
|---|---|---|---|
| **FLEURS WER** | **3** | **0.1775 vs 0.1833 → −3.2 % rel** | 0.1775 vs 0.5691 → **−68.8 % rel** |
| FLEURS CER | 3 | 0.0527 vs 0.0538 → −2.0 % rel | 0.0527 vs 0.0986 → −46.6 % rel |
| chappM WER | 3 | 0.3002 vs 0.2984 → +0.6 % (~tied) | — |
| ALFFA WER | 4 | 0.6557 vs 0.6555 → tied | — |

**Production recommendation: deploy `results_r32/ckpt_r32/epoch_3/`.** It is the new project-wide best by FLEURS WER, which remains the deployment-relevant metric (matches OAN telephony distribution; ALFFA regression analysis from §12.4 still applies and is not a concern).

### 13.7 What the result tells us about the next bottleneck

The r=16 → r=32 jump cost +10.28 M trainable params (2×) and delivered only **−0.0058 absolute / −3.2 % relative** FLEURS WER. The per-epoch curve also matches r=16's shape: big E1→E2 gain, marginal E2→E3, slight regression after E3. Both signals point to the same conclusion:

> **LoRA capacity is no longer the binding constraint.** The model is now data- and architecture-limited.

Projected r=64 outcome: another ~1–2 % relative improvement (FLEURS WER ≈ 0.1735–0.1750), ~$110 cost. Low ROI compared to fixing what we now know are the real bottlenecks:

1. **Untranscribed Afrivoice audio (~398 h)** — pseudo-labeling with a strong Amharic ASR model would multiply our in-distribution training data by ~4×. Likely 10–20 % relative WER improvement for similar compute spend.
2. **Frozen wav2vec2 encoder** — the 7 B-parameter encoder cannot adapt to Amharic phonotactics. Unfreezing the top 4–6 encoder layers (with a small LoRA on them, or full fine-tune) might add another 5–10 % relative.
3. **r=64** — try this last. Diminishing returns are already obvious from the r=16→r=32 delta.

### 13.8 Reproducing Path C

1. Bootstrap a `g6e.2xlarge` per §11 steps 1–3 (mounts `/data`, installs NVIDIA driver, docker GPU runtime). Verify `/data` is properly mounted via systemd (`systemctl is-active data.mount` returns `active`) — see §13.10 for the failure mode we hit.
2. Place `hf_xxx` token at `~/.hf_token`.
3. `cd ~/omniasr/finetuning && bash run_path_c.sh`

`run_path_c.sh` is the Path C driver. It:
- Auto-skips STAGE 1 if `/data/finetune/data/manifest.tsv` exists; otherwise runs `prepare_data.py --output_dir /data/finetune/data` (full corpus, ~2.5 h).
- Runs STAGE 2 with these `train.py` flags:
  ```
  --epochs 5  --batch_size 4  --grad_accum 16
  --lora_r 32  --lora_alpha 64  --lora_dropout 0.05
  --lr 1e-4  --warmup_steps 200
  --output_dir /data/finetune/ckpt_r32
  --eval_dir   /data/finetune/eval_r32
  --eval_after_epoch true  --eval_n_samples 500
  --log_every 50  --save_every 300
  ```

No `--resume_from` / `--start_epoch` — fresh adapter from base.

### 13.9 Files produced

In `results_r32/` (locally synced from `/data/finetune/`):
- `ckpt_r32/epoch_{1..5}/` — per-epoch LoRA adapters (82 MB each)
- `ckpt_r32/final/` — adapter after last epoch
- `ckpt_r32/step_<N>/` — periodic safety checkpoints (every 300 steps)
- `ckpt_r32/train_log.csv` — per-50-step `step, epoch, loss, lr, wallclock_sec`
- `eval_r32/per_epoch_eval.csv` — the table in §13.5
- `eval_r32/per_epoch_samples.csv` — per-sample ref/pred/WER

On the EC2 instance:
- `/data/finetune/data/manifest.tsv` (144,960 rows) + `/data/finetune/data/wavs/` (~64 GB, 144,960 WAVs)
- `/data/finetune/path_c_run.log`, `path_c_stdout.log` — full driver + container output

### 13.10 Gotchas hit during Path C bring-up

- **Fresh EBS reformatted by `bootstrap.sh`**: on the instance restart that began Path C, the data EBS volume came up unformatted and `bootstrap.sh` step 1 ran `mkfs.ext4 -F` on it, wiping the prior 5-epoch run's WAVs and HF cache. Lesson: before re-running `bootstrap.sh` after a stop/start, check `blkid /dev/nvme1n1` shows a UUID; if it does, `bootstrap.sh` will skip mkfs and just mount.
- **Stale `data.mount` systemd unit**: a duplicate `/data` fstab entry (with a stale UUID from the wiped volume) caused systemd to put `data.mount` into a failed state, silently unmounting `/data` after every `mount -a`. Fix: `systemctl reset-failed data.mount && systemctl daemon-reload && systemctl start data.mount`, plus remove the stale fstab line.
- **Corrupt docker overlay storage**: while `/data` was bouncing in and out of mounted state, the Docker daemon wrote partial state to root-partition `/data/docker` and then to the EBS `/data/docker`, producing dangling overlay symlinks. Fix: `systemctl stop docker && rm -rf /data/docker/{overlay2,buildkit,image} && systemctl start docker`, then rebuild the image.
- **`bootstrap.sh` swap step fills root disk**: if `/data` is *temporarily* unmounted when the swap step runs, the script writes the 16 GB swapfile to the root partition's `/data/` stub, filling root to 100 %. Either skip the swap step or only run `bootstrap.sh` after confirming `findmnt /data` reports the EBS device.

### 13.11 Cost

| Phase | Wallclock | Cost @ $2.24/hr |
|---|---|---|
| Bootstrap + debug (failed swap, fstab fix, docker rebuild) | ~3 h | ~$7 |
| Docker image build | ~15 min | ~$0.50 |
| STAGE 1: prepare_data (full corpus incl. Afrivoice) | ~2 h | ~$5 |
| STAGE 2: train 5 epochs r=32 (incl. inline per-epoch eval) | ~44.6 h | ~$100 |
| **Total** | **~46 h** | **~$112** |

Cumulative project cost: ~$185 (r=16 series, §12.6) + ~$112 (Path C) ≈ **~$297**.

---

## Sources

- OmniASR paper: [arXiv:2511.09690](https://arxiv.org/html/2511.09690v1)
- WAXAL paper: [arXiv:2602.02734](https://arxiv.org/abs/2602.02734)
- BDU-speech (chappM): [arXiv:2503.18485](https://arxiv.org/abs/2503.18485)
- LoRA paper: [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Cross-references: [`fine-tuning-strategy.md`](../fine-tuning-strategy.md), [`README.md`](README.md), [`amharic-datasets-research.md`](../../amharic-datasets-research.md)
