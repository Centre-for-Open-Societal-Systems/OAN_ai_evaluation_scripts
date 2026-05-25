# OmniASR Fine-Tuning Strategy for Amharic

## Existing Benchmark Baseline (no fine-tuning)

Before deciding on a fine-tuning plan, the existing `asr_test/omniasr/` benchmark already evaluated
`omniASR_LLM_7B_v2` on 4 Amharic ASR datasets (50 samples each, A10G g5.xlarge):

| Dataset | WER | CER | Avg Latency | RTF |
|---------|-----|-----|-------------|-----|
| `shunyalabs/amharic-speech-dataset` | **0.0558** | **0.0154** | 1.44s | 0.115 |
| `ALFFA_PUBLIC/amharic-test` | 0.1479 | 0.0343 | 1.06s | 0.141 |
| `google/fleurs (am_et)` | 0.5691 | 0.0986 | 1.47s | 0.122 |
| `KYAGABA/combined_amharic_speech_dataset` | 0.9779 | 0.1065 | 0.92s | 0.112 |

**Key insight**: shunyalabs is already at **5.6% WER zero-shot** — the encoder backbone is strong
and headroom on clean studio audio is small. The realistic fine-tuning win is on noisier,
domain-specific, or regional-accent audio (BDU, agricultural conversations).

> ⚠️ **FLEURS outlier (0.57 WER)**: this is suspicious given the much lower CER (0.099). Likely a
> text-normalization mismatch (Ethiopic punctuation, Arabic numerals, homophones) rather than
> acoustic failure. Apply normalization comparable to `f5tts/ec2/amharic_tts_normalizer.py` before
> scoring to confirm.

---

## Model Variants: W2V vs CTC vs LLM

All three variants share the same 7B-parameter wav2vec2 **encoder backbone**. The difference is the **decoder**:

| Variant | Decoder | Speed | Accuracy | Language Conditioning |
|---------|---------|-------|----------|-----------------------|
| **omniASR_W2V_7B** | None — encoder only (SSL pretraining) | N/A | Used as backbone for CTC/LLM | ✗ |
| **omniASR_CTC_7B** | Linear CTC layer | 16× faster than LLM | Good, slightly weaker on edge cases | ✗ |
| **omniASR_LLM_7B** | Transformer LLM decoder (Llama-style) | ~1× baseline | Best accuracy, handles long-form better | ✓ |
| **omniASR_LLM_7B_v2** | Same LLM decoder, newer weights | ~1× | Improved over v1 | ✓ |

**Current model** (`omniASR_LLM_7B_v2`) is the latest LLM variant — best accuracy, supports language code
conditioning (`amh_Ethi`), and is the default choice for Amharic fine-tuning.

### Can we fine-tune the CTC variant instead?

#### Plain-language explanation (CTC vs LLM_v2)

Both variants share the same **"ear"** (the 7B-parameter wav2vec2 encoder that listens to audio
and converts it to a numerical representation). What differs is the **"mouth"** — the decoder
that turns those numbers back into Amharic text.

**CTC = the fast typist (stenographer).** Hears a sound → writes a letter. Each letter is decided
independently based only on what was just heard. Very fast (just "sound in, letter out") but with
no sense of broader context. If two Amharic words sound similar (homophones like ሃ / ሐ / ኃ, or
ብር vs ብርዕ), the stenographer can't reason "given the rest of the sentence, it must be this one"
— they just type what they heard.

- ✅ Good at: short utterances, real-time captioning, anything where speed matters
- ❌ Weak at: long sentences, ambiguous audio, noisy input

**LLM (V2) = the language-savvy interpreter.** Hears the audio chunk → *thinks* → composes the
text. Has a small ChatGPT-style brain inside that knows Amharic grammar and word patterns. When
audio is unclear, it can fill in gaps based on what makes sense linguistically. Cost: ~16× slower
because of all that thinking.

- ✅ Good at: long audio, noisy audio, distinguishing similar-sounding words
- ❌ Weak at: real-time use cases where every millisecond matters

| Layperson view | CTC | LLM (V2) |
|---|---|---|
| Style | Touch typist | Interpreter |
| Speed | Fast | Slow (~16× slower) |
| Thinks ahead? | No | Yes |
| Handles ambiguity? | Poorly | Well |
| Cost to run | Cheap | Expensive |

**Use-case mapping**:
- *Single-language telephony, sub-100 ms latency required, no expansion plan* → **CTC**. Fast
  response and lower hosting cost dominate; the lack of language conditioning doesn't matter for
  one language.
- *Offline transcription of a noisy 10-minute radio show* → **LLM (V2)**. Accuracy matters, latency
  doesn't.
- *Telephony with multi-language roadmap (OAN case)* → **LLM (V2)** — see next subsection.

**On the accuracy gap**: in published benchmarks, CTC is usually only **~1–3% worse WER** than the
LLM version on clean speech. The accuracy delta is small; the architectural delta around language
conditioning (next subsection) is what drives the OAN recommendation.

#### Multi-language roadmap — why this flips the OAN recommendation to LLM (V2)

OAN is Ethiopia-focused with a near-certain expansion path beyond Amharic to **Oromo (orm), Tigrinya
(tir), and Somali (som)**. That changes the economics:

**LLM (V2) is multilingual by design.** It was pre-trained on 1,690 languages and accepts a
`lang='amh_Ethi'` (or `'orm_Latn'`, `'tir_Ethi'`, etc.) token at inference. To add a new language
you train **one LoRA adapter** (tens of MBs) on top of the same base model. The caller's metadata
or DNIS sets the token at runtime — no language detection required. One deployment, N languages.

**CTC has no language switch.** The decoder is a flat character projection. Each new language
needs (a) its own fine-tuned CTC head with the new vocabulary, and (b) an upstream **language
detection classifier** to route incoming calls to the right model. Hosting scales linearly per
language.

| Aspect (at 5 supported languages) | LLM (V2) | CTC |
|---|---|---|
| Models to maintain | 1 base + 5 LoRA adapters (~MBs each) | 5 full models (7B each) |
| GPU memory at runtime | ~15 GB (one model, adapters hot-swapped) | ~75 GB resident, or hot-swap with cold-start latency |
| Need upstream language detector? | No — caller metadata sets `lang=` token | Yes — extra component to build, train, monitor |
| Adding language #6 | Train one LoRA adapter, deploy | Train full new model + retrain language detector |
| Effort if roadmap changes mid-flight | LoRA adapters carry forward to any future architecture | CTC heads thrown away — redo as LoRA on LLM |

**The "wasted effort" risk**: if you fine-tune CTC for Amharic now and later need Oromo + Tigrinya,
you don't extend the CTC work — you start over with LoRA on the LLM variant. Every hour of CTC
fine-tuning is sunk cost the moment language #2 enters the roadmap.

**Bottom line for OAN**: the multi-language roadmap shifts the right default from CTC to **LLM (V2)**.
Use CTC only if (a) sub-100 ms latency is a hard requirement *and* (b) the multi-language plan is
>2 years out or genuinely uncertain.

#### Technical trade-offs

| Aspect | CTC variant | LLM variant (default) |
|--------|-------------|-----------------------|
| Decoder size | Linear projection over vocab (~MBs) | Llama-style transformer (~hundreds of MBs) |
| Inference speed | **16× faster** than LLM | 1× baseline |
| Language conditioning | ❌ no `lang=` token — must train a per-language head | ✅ `amh_Ethi` token re-uses cross-lingual decoder |
| Long-form / homophone handling | Slightly weaker (no LM-style decoder context) | Better (LLM decoder smooths over noise) |
| Fine-tuning footprint | Encoder-frozen + new CTC head fits a **single A10G 24GB easily** | LoRA on decoder also fits A10G; full FT needs multi-GPU |
| Best for | Real-time / streaming Amharic ASR, edge deployment, narrow-domain (agricultural) | Highest absolute accuracy, long-form transcription |

**Recommendation**:
- **Default (OAN, multi-language roadmap)** → **`omniASR_LLM_7B_v2`**. One base model + per-language
  LoRA adapters scales cleanly to Oromo / Tigrinya / Somali; no language detector to maintain; CTC
  fine-tuning effort would be sunk cost the moment language #2 enters the roadmap.
- **Single-language deployments with hard latency budgets (<100 ms)** and no expansion plan
  within 2 years → **`omniASR_CTC_7B`**. The 16× speedup justifies the per-language model
  duplication overhead.
- **Maximum accuracy on long-form / noisy audio** → **`omniASR_LLM_7B_v2`** regardless of language
  count.

For the OAN pipeline (telephony → Pipecat → 8 kHz G.711) **with the planned expansion to additional
Ethiopian languages**, **LLM (V2) is the right default**. The plan below covers both variants —
only the "Approach" column changes between them.

---

## Training Data Contamination Analysis

OmniASR was trained on **~120,710 hours across 1,690 languages**. The open-source portion (15,000 hrs)
explicitly includes (from arXiv:2511.09690):

> *"ALFFA, LibriSpeech, CSS10, Common Voice v22, VoxPopuli, VoxLingua-107, MLS, FLEURS, NaijaVoices..."*

### Dataset-by-Dataset Verdict

| Dataset | Used in OmniASR Training? | Fine-tuning Risk |
|---------|--------------------------|------------------|
| **google/WaxalNLP (amh_asr)** | ❌ NO — released 2026-02-02, **after** OmniASR's training cutoff (paper Nov 2025) | **Safe** — contamination-free by construction |
| **google/fleurs (am_et)** | ✅ YES — FLEURS explicitly listed | **High** — train split likely seen. Use FLEURS **test** split for evaluation only, never for fine-tuning |
| **ALFFA_PUBLIC/amharic-test** | ✅ YES — ALFFA explicitly listed | **Medium** — ALFFA train split was used. Test split *may* have been held out but not guaranteed |
| **shunyalabs/amharic-speech-dataset** | ❌ NO — zero mention in paper or corpus | **Safe** for both fine-tuning and evaluation |
| **KYAGABA/combined_amharic_speech_dataset** | ✅ Confirmed FLEURS overlap (3,163 samples via `KYAGABA/FLEURS_AMHARIC`); likely also includes Common Voice + ALFFA — see [`amharic-datasets-research.md`](../../amharic-datasets-research.md) §3 | **High** — avoid entirely |
| **chappM/amharic-bdu-asr** | ❌ NO — based on BDU-speech dataset (Yohannes A. Ejigu, Figshare / arXiv:2503.18485), independent of OmniASR | **Safe** — 42k samples, 12.7 GB |

---

## Recommended Dataset Usage (priority order)

### ✅ Fine-tuning (use these, in this order)

1. **`google/WaxalNLP` (`amh_asr` config)** — ~125k transcribed clips, ~50–100 hours, 16 kHz mono,
   CC-BY-SA-4.0, contributed by Digital Umuganda. Proper train/validation/test splits. Largest
   contamination-free Amharic corpus available, broadest speaker diversity. **Primary fine-tuning data.**
2. **`shunyalabs/amharic-speech-dataset`** — 36,064 train samples, 14.1 GB. Already strong baseline
   (5.6% WER) — useful for training stability and as a held-out validation signal.
3. **`chappM/amharic-bdu-asr`** — 32,901 train samples, 12.7 GB, CC-BY-4.0. Independent academic
   source from Bahir Dar University; covers a different regional variety than Addis-centric corpora.
   Variable sampling rates → resample to 16 kHz before use.

### ⚠️ Evaluation only

- `google/fleurs (am_et)` — **test split only**
- `chappM/amharic-bdu-asr` — test split (uncontaminated)
- `ALFFA_PUBLIC/amharic-test` — use cautiously (contamination not guaranteed-clean)

### ❌ Avoid

- `KYAGABA/combined_amharic_speech_dataset` — confirmed FLEURS overlap, no test split
- FLEURS train, ALFFA train — directly seen during OmniASR pre-training

For full per-dataset details (origin, license, demographics, overlap analysis) see
[`amharic-datasets-research.md`](../../amharic-datasets-research.md).

---

## Recommended Fine-Tuning Setup

| Property | LLM variant (default) | CTC variant (latency-first) |
|----------|----------------------|------------------------------|
| Base model | `facebook/omniASR-LLM-7B-v2` | `facebook/omniASR-CTC-7B` |
| Approach | LoRA / adapter on the LLM decoder; freeze wav2vec2 encoder in phase 1 | Replace / fine-tune the CTC head with Amharic vocab; freeze encoder in phase 1 |
| Why this approach | Encoder is already strong (5.6% WER on shunyalabs) — most gain is in decoder adaptation. Full 7B FT needs ≥40 GB VRAM single-GPU or multi-GPU FSDP; LoRA fits a single 48 GB GPU but **does not fit A10G 24 GB** (see callout below) | CTC head is tiny (linear projection); training the head + tokenizer over Amharic graphemes is cheap, but the frozen 7B encoder forward pass still needs ≥30 GB VRAM with batch ≥4 |
| Conditioning | `lang='amh_Ethi'` at training time | Single-language head — no `lang=` token needed |
| Audio preprocessing | 16 kHz mono, cap ~30s, dedupe against FLEURS/ALFFA test sets by transcription hash | Same |
| Text normalization | Apply Ethiopic punctuation + numeral + homophone normalization (cf. `f5tts/ec2/amharic_tts_normalizer.py`) before computing loss/metrics | Same — CTC is more sensitive to tokenizer mismatch, normalize aggressively |
| Tooling | `omnilingual-asr` + HuggingFace `peft` (LoRA) | `omnilingual-asr` + native CTC training loop (no `peft` needed) |

### ⚠️ Why A10G 24 GB is NOT enough for fine-tuning (empirical + arithmetic)

The benchmark instance (`g5.xlarge`, A10G 24 GB, 16 GB system RAM + 16 GB swap) successfully runs
**inference** but **fails fine-tuning** — empirically confirmed on this project. The arithmetic:

| Memory line item | Inference | LoRA fine-tune | Full FT |
|---|---|---|---|
| Model weights (7B at bf16) | ~14 GB | ~14 GB | ~14 GB |
| Activations (forward pass, frozen encoder + decoder, 30s audio) | ~4–6 GB | ~8–12 GB stored for backward | ~8–12 GB stored for backward |
| Gradients (only for trainable params) | 0 | ~50 MB (LoRA adapters) | ~14 GB (full model in bf16) |
| Optimizer state (AdamW: 2× params) | 0 | ~100 MB | ~28 GB (fp32 momentum + variance) |
| CUDA kernels / fragmentation overhead | ~2 GB | ~2 GB | ~2 GB |
| **Total VRAM** | **~20 GB** (fits A10G 24 GB) | **~25–30 GB** (exceeds A10G 24 GB) | **~60–70 GB** (needs A100 80 GB or multi-GPU) |

This matches Hugging Face's published guidance for OmniASR-LLM-7B (~20 GB inference VRAM) and the
README's note that the model load alone uses ~15 GB system RAM during inference. Fine-tuning adds
backward-pass activation storage, which is the line item that pushes A10G over its 24 GB ceiling.

**System RAM is also a problem at g5.xlarge size (16 GB)**: the combined fine-tuning corpus
(WaxalNLP ~10–20 GB + shunyalabs 14.1 GB + chappM 12.7 GB ≈ 40 GB on disk) plus PyTorch DataLoader
worker processes plus HF datasets cache plus the staged-on-CPU model weights overwhelm 16 GB long
before VRAM pressure kicks in. Need ≥64 GB system RAM for a comfortable run.

### Instance type per scenario (AWS) — corrected

| Scenario | Instance | GPU(s) | System RAM | Approx. cost | Verdict |
|----------|----------|--------|-----------|--------------|---------|
| **Inference only** (benchmark) | `g5.xlarge` | 1× A10G 24 GB | 16 GB + 16 GB swap | ~$1.00/hr | ✅ Already used; works with swap |
| **LoRA fine-tune (recommended)** | `g6e.2xlarge` | 1× **L40S 48 GB** | 64 GB | ~$2.24/hr | ✅ **Recommended** — single-GPU simplicity, fits LoRA with headroom, enough RAM for dataloader |
| LoRA fine-tune (alternative, single A100) | `p4d.24xlarge` | 1× A100 40 GB (of 8) | 1152 GB | ~$32.77/hr | ⚠️ Only if no g6e capacity in region — overkill cost-wise |
| Full FT, multi-GPU FSDP | `g5.12xlarge` | 4× A10G 24 GB (96 GB total) | 192 GB | ~$5.67/hr | ⚠️ Possible with FSDP / DeepSpeed ZeRO-3, adds parallelism complexity |
| Full FT, simpler / faster | `p4d.24xlarge` | 8× A100 40 GB (320 GB) | 1152 GB | ~$32.77/hr | ⚠️ Highest throughput; only if budget allows |
| ❌ A10G 24 GB single GPU | `g5.xlarge` / `g5.2xlarge` / `g5.4xlarge` | 1× A10G 24 GB | 16–64 GB | — | ❌ **Confirmed insufficient** for any fine-tuning of this model |

**Default pick** for the OAN pipeline: **`g6e.2xlarge` (L40S 48 GB, 64 GB RAM)** — single GPU keeps
training simple, 48 GB VRAM accommodates LoRA on the 7B model with headroom for batch=8 and ~30s
audio clips, and 64 GB RAM handles the streaming dataloader for the combined ~40 GB corpus.

> ⚠️ **GPU compatibility constraint**: OmniASR requires bfloat16 (compute capability 8.0+, Ampere
> or later). Both A10G and L40S satisfy this. T4 (compute 7.5) will fail with a bfloat16 error —
> see `asr_test/omniasr/README.md`. Quantization paths (QLoRA / 4-bit) are not yet validated against
> the `omnilingual-asr` + fairseq2 stack, so **do not assume you can shrink onto A10G with 4-bit**.

### Expected training time (single L40S 48 GB, encoder frozen)

| Variant | Throughput | 1 epoch over WaxalNLP + shunyalabs + chappM (~195k samples) |
|---------|-----------|-------------------------------------------------------------|
| CTC head FT | Faster (smaller decoder) | **~5–7 hours** |
| LLM LoRA | Slower (transformer decoder) | **~7–10 hours** |

L40S has roughly 1.5–2× A10G's effective bf16 throughput, so estimates are slightly tighter than
the earlier A10G projections.

> ⚠️ **Dependency conflict**: `omnilingual-asr` requires `datasets==1.8` and a fairseq2 CUDA 12.8
> wheel (see `asr_test/omniasr/README.md`). The fine-tuning Docker image must be separate from any
> image pulling current `datasets`/`transformers` — same isolation pattern as the benchmark image.

```bash
# LLM variant — LoRA on the decoder (default)
python finetune_omni_amharic.py \
    --model_name facebook/omniASR-LLM-7B-v2 \
    --lang amh_Ethi \
    --datasets google/WaxalNLP:amh_asr,shunyalabs/amharic-speech-dataset,chappM/amharic-bdu-asr \
    --freeze_encoder true \
    --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
    --learning_rate 1e-4 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 8 \
    --output_dir /data/evaluation/omniasr-amh-lora

# CTC variant — fine-tune the CTC head
# Use only if multi-language is NOT planned and sub-100 ms latency is required.
# Per-language CTC heads do not carry forward to a multi-language deployment.
python finetune_omni_amharic.py \
    --model_name facebook/omniASR-CTC-7B \
    --datasets google/WaxalNLP:amh_asr,shunyalabs/amharic-speech-dataset,chappM/amharic-bdu-asr \
    --freeze_encoder true \
    --train_ctc_head true \
    --learning_rate 3e-4 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 16 \
    --output_dir /data/evaluation/omniasr-amh-ctc
```

---

## Quality Targets After Fine-tuning

| Dataset | Baseline WER | Target WER (post-FT) |
|---------|--------------|----------------------|
| shunyalabs | 0.0558 | < 0.04 |
| ALFFA test | 0.1479 | < 0.10 |
| chappM (test) | TBD — run baseline first | < 0.10 |
| FLEURS test | 0.5691 (likely normalization-inflated) | < 0.30 (after normalization fix) |

The chappM test baseline is currently unmeasured — running it before fine-tuning gives a clean
out-of-distribution sanity check (chappM was not in OmniASR's training data).

---

## Sources

- [Omnilingual ASR paper (arXiv:2511.09690)](https://arxiv.org/html/2511.09690v1)
- [facebook/omniASR-LLM-7B on HuggingFace](https://huggingface.co/facebook/omniASR-LLM-7B)
- [facebook/omnilingual-asr-corpus](https://huggingface.co/datasets/facebook/omnilingual-asr-corpus)
- [google/WaxalNLP — HuggingFace](https://huggingface.co/datasets/google/WaxalNLP)
- [WAXAL paper (arXiv:2602.02734)](https://arxiv.org/abs/2602.02734)
- [Google blog: Introducing WAXAL](https://blog.google/intl/en-africa/company-news/outreach-and-initiatives/introducing-waxal-a-new-open-dataset-for-african-speech-technology/)
- [shunyalabs/amharic-speech-dataset](https://huggingface.co/datasets/shunyalabs/amharic-speech-dataset)
- [chappM/amharic-bdu-asr](https://huggingface.co/datasets/chappM/amharic-bdu-asr)
- [Ejigu 2025 — Whispering in Amharic (arXiv:2503.18485)](https://arxiv.org/abs/2503.18485)
- [KYAGABA/FLEURS_AMHARIC](https://huggingface.co/datasets/KYAGABA/FLEURS_AMHARIC)
- Cross-references: [`amharic-datasets-research.md`](../../amharic-datasets-research.md), [`f5tts/tts-fine-tuning-strategy.md`](../../f5tts/tts-fine-tuning-strategy.md), [`asr_test/omniasr/README.md`](README.md)
