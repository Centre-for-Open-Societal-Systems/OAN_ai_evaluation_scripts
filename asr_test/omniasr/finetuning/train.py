#!/usr/bin/env python3
"""
OmniASR Amharic — LoRA Fine-tuning
==================================

Fine-tunes `facebook/omniASR-LLM-7B-v2` on Amharic data with a LoRA adapter
on the LLM decoder. The wav2vec2 encoder stays frozen — its zero-shot Amharic
WER on shunyalabs is already ~5.6 %, so the gain is in decoder adaptation.

Hardware: tested target is `g6e.2xlarge` (1× L40S 48 GB, 64 GB RAM). A10G 24 GB
is empirically insufficient — see `../fine-tuning-strategy.md`.

Usage:
    python3 train.py --data_dir /data/finetune/data --output_dir /data/finetune/ckpt

NOTE on the omnilingual-asr API:
    The public `omnilingual_asr` package exposes `ASRInferencePipeline` for
    inference. Its underlying nn.Module is exposed as `pipe.model` at runtime;
    we attach LoRA there. If the private API changes between versions, the
    `_attach_lora` helper below is the single place to adjust.
"""

import argparse
import csv
import math
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--data_dir',     default='/data/finetune/data')
parser.add_argument('--output_dir',   default='/data/finetune/ckpt')
parser.add_argument('--model_card',   default='omniASR_LLM_7B_v2')
parser.add_argument('--lang',         default='amh_Ethi')
parser.add_argument('--epochs',           type=int,   default=5)
parser.add_argument('--batch_size',       type=int,   default=32)
parser.add_argument('--grad_accum',       type=int,   default=2)
parser.add_argument('--lr',               type=float, default=1e-4)
parser.add_argument('--warmup_steps',     type=int,   default=200)
parser.add_argument('--save_every',       type=int,   default=0,
                    help='Save every N optimizer steps (0 = save per-epoch only).')
parser.add_argument('--log_every',        type=int,   default=50)
parser.add_argument('--lora_r',           type=int,   default=16)
parser.add_argument('--lora_alpha',       type=int,   default=32)
parser.add_argument('--lora_dropout',     type=float, default=0.05)
parser.add_argument('--seed',             type=int,   default=42)
parser.add_argument('--eval_after_epoch', type=lambda v: v.lower() in ('1','true','yes'),
                    default=True)
parser.add_argument('--eval_n_samples',   type=int,   default=500)
parser.add_argument('--eval_dir',         default='/data/finetune/eval')
parser.add_argument('--resume_from',      default=None,
                    help='Path to LoRA adapter dir to resume from (e.g. /data/finetune/ckpt/epoch_2)')
parser.add_argument('--start_epoch',      type=int,   default=0,
                    help='Epoch index to start from when resuming (0-based; e.g. 2 means start at the 3rd epoch)')
args = parser.parse_args()


os.makedirs(args.output_dir, exist_ok=True)
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DTYPE  = torch.bfloat16


# ── Dataset ───────────────────────────────────────────────────────────────────
@dataclass
class Sample:
    audio_path: str
    transcript: str
    lang:       str
    source:     str


class AmharicASRDataset(Dataset):
    def __init__(self, manifest_path):
        self.samples = []
        with open(manifest_path, encoding='utf-8') as f:
            for row in csv.reader(f, delimiter='\t'):
                if len(row) >= 4:
                    self.samples.append(Sample(*row[:4]))
        if not self.samples:
            raise RuntimeError(f'No rows in manifest: {manifest_path}')
        print(f'Loaded {len(self.samples)} training samples from {manifest_path}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        wav, sr = sf.read(s.audio_path, dtype='float32')
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        # Per-clip z-score normalization to match the OmniASR inference
        # pipeline (omnilingual_asr add_waveform_processing(..., normalize_audio=True)).
        # Without this, training sees raw audio while inference sees normalized
        # audio — a train/test distribution mismatch that costs WER.
        wav = (wav - wav.mean()) / (wav.std() + 1e-7)
        return {
            'waveform':    torch.from_numpy(wav),
            'sample_rate': int(sr),
            'transcript':  s.transcript,
            'lang':        s.lang,
        }


def collate_fn(batch):
    """Pad waveforms to longest in batch; keep transcripts as a list."""
    max_len = max(b['waveform'].shape[0] for b in batch)
    waveforms = torch.zeros(len(batch), max_len, dtype=torch.float32)
    lengths   = torch.zeros(len(batch), dtype=torch.long)
    for i, b in enumerate(batch):
        n = b['waveform'].shape[0]
        waveforms[i, :n] = b['waveform']
        lengths[i] = n
    return {
        'waveforms':   waveforms,
        'lengths':     lengths,
        'transcripts': [b['transcript'] for b in batch],
        'langs':       [b['lang'] for b in batch],
    }


# ── Model loading + LoRA injection ────────────────────────────────────────────
def load_omniasr(model_card):
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
    print(f'Loading {model_card}...')
    pipe = ASRInferencePipeline(model_card=model_card)
    print('Pipeline ready.')
    return pipe


def _is_encoder_path(name: str) -> bool:
    n = name.lower()
    return 'encoder' in n or 'wav2vec' in n


def _is_lora_target(name: str) -> bool:
    """
    Only LoRA-adapt the LLM decoder transformer block Linears
    (llama_decoder.layers.<N>.{self_attn,ffn}.<projection>).

    This explicitly excludes:
      - encoder / encoder_frontend / encoder_proj (frozen anyway)
      - final_proj (huge: hidden × vocab; LoRA on it costs ~5 GB transient
        VRAM per step from the doubled (B,T,vocab) tensors and is low-value
        for transfer learning)
      - text_frontend / lang_embeddings (small embeddings, not Linears we
        want to adapt)
    """
    return name.startswith('llama_decoder.layers.')


def _swap_fairseq2_linears(model: torch.nn.Module) -> int:
    """
    Replace `fairseq2.nn.Linear` with `torch.nn.Linear` (decoder side only),
    preserving weights, bias, dtype, and device.

    PEFT's LoRA only recognizes a fixed set of module classes
    (`torch.nn.Linear`, `torch.nn.Embedding`, `torch.nn.Conv*`,
    `transformers.pytorch_utils.Conv1D`, `torch.nn.MultiheadAttention`).
    fairseq2's custom Linear is functionally equivalent but is its own class,
    so peft's isinstance check rejects it. Swapping in-place lets peft attach
    LoRA adapters; the encoder is left untouched (it stays frozen anyway).
    """
    try:
        from fairseq2.nn import Linear as Fs2Linear
    except ImportError:
        return 0

    swapped = 0
    for parent_name, parent in model.named_modules():
        if _is_encoder_path(parent_name):
            continue
        for child_name, child in list(parent.named_children()):
            if isinstance(child, Fs2Linear):
                in_dim   = getattr(child, 'input_dim',  None) or child.weight.shape[1]
                out_dim  = getattr(child, 'output_dim', None) or child.weight.shape[0]
                has_bias = getattr(child, 'bias',       None) is not None
                new = torch.nn.Linear(in_dim, out_dim, bias=has_bias)
                with torch.no_grad():
                    new.weight.copy_(child.weight)
                    if has_bias:
                        new.bias.copy_(child.bias)
                new = new.to(dtype=child.weight.dtype, device=child.weight.device)
                setattr(parent, child_name, new)
                swapped += 1
    return swapped


def _attach_lora(model: torch.nn.Module, r, alpha, dropout, resume_from=None):
    """
    Wrap the LLM decoder's linear projections with LoRA, or resume from a saved adapter.

    Steps:
      1. Freeze the encoder.
      2. Swap fairseq2.Linear → torch.nn.Linear in the decoder so peft can see them.
      3. If `resume_from` points to an existing adapter dir, load it via
         PeftModel.from_pretrained(..., is_trainable=True). Otherwise, create a
         fresh LoRA adapter via get_peft_model.
    """
    from peft import LoraConfig, get_peft_model, PeftModel

    print('Model top-level children:')
    for n, _ in model.named_children():
        print(f'  - {n}')

    # 1. Freeze encoder
    n_frozen = 0
    for n, p in model.named_parameters():
        if _is_encoder_path(n):
            p.requires_grad = False
            n_frozen += 1
    print(f'Froze {n_frozen} encoder parameters')

    # 2. Swap fairseq2.Linear → torch.nn.Linear in decoder
    # (must do this BEFORE loading saved adapter — the adapter targets the
    # swapped torch.nn.Linear modules, not the original fairseq2.Linear ones)
    swapped = _swap_fairseq2_linears(model)
    print(f'Swapped {swapped} fairseq2.Linear → torch.nn.Linear (decoder side)')

    # Resume path: load existing adapter and return early
    if resume_from and os.path.isdir(resume_from):
        print(f'Resuming from saved adapter: {resume_from}')
        peft_model = PeftModel.from_pretrained(model, resume_from, is_trainable=True)
        trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in peft_model.parameters())
        print(f'Adapter loaded. Trainable {trainable/1e6:.2f} M / Total {total/1e9:.2f} B '
              f'({100*trainable/total:.3f} %)')
        return peft_model

    # 3. Collect decoder Linear module names for explicit LoRA targeting.
    # Restricted to llama_decoder.layers.* — excludes final_proj (vocab head)
    # and any top-level Linears whose LoRA forward would cost outsized VRAM.
    decoder_linears = [
        n for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and _is_lora_target(n)
    ]
    print(f'Decoder transformer-block Linear modules (LoRA targets): {len(decoder_linears)}')
    if decoder_linears:
        print(f'  sample: {decoder_linears[:5]}')
    else:
        raise RuntimeError(
            'No decoder nn.Linear modules found after swap. '
            'Check the model structure printout above and adjust _is_encoder_path().'
        )

    # task_type=None avoids PEFT trying to bind HF-Transformers generation
    # hooks (prepare_inputs_for_generation, etc.) that fairseq2 models don't
    # expose. Our custom training loop doesn't need them.
    lora_cfg = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout, bias='none',
        target_modules=decoder_linears,
    )
    peft_model = get_peft_model(model, lora_cfg)

    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in peft_model.parameters())
    print(f'LoRA attached. Trainable {trainable/1e6:.2f} M / Total {total/1e9:.2f} B '
          f'({100*trainable/total:.3f} %)')
    return peft_model


def compute_loss(pipe, batch):
    """
    Forward pass returning a scalar loss.

    OmniASR's `Wav2Vec2LlamaModel.forward(batch: Seq2SeqBatch)` returns the
    training loss directly when `return_logits=False, return_decoder_inputs=False`
    (the default). We just need to build the Seq2SeqBatch ourselves.

    Tokenization uses `pipe.token_encoder` (a fairseq2 TextTokenEncoder created
    by the pipeline at init time), which is callable on a single string.
    """
    from fairseq2.datasets.batch import Seq2SeqBatch

    waveforms = batch['waveforms'].to(DEVICE, dtype=DTYPE)
    src_seq_lens = [int(L) for L in batch['lengths'].tolist()]

    # Tokenize each transcript → 1D Tensor of int64 token IDs
    target_id_lists = [pipe.token_encoder(t) for t in batch['transcripts']]
    pad_idx = getattr(pipe.tokenizer.vocab_info, 'pad_idx', 0) or 0
    max_tgt_len = max(int(t.shape[0]) for t in target_id_lists)

    target_seqs = torch.full(
        (len(target_id_lists), max_tgt_len), pad_idx,
        dtype=torch.long, device=DEVICE,
    )
    target_seq_lens = []
    for i, t in enumerate(target_id_lists):
        n = int(t.shape[0])
        target_seqs[i, :n] = t.to(DEVICE)
        target_seq_lens.append(n)

    seq2seq_batch = Seq2SeqBatch(
        source_seqs=waveforms,
        source_seq_lens=src_seq_lens,
        target_seqs=target_seqs,
        target_seq_lens=target_seq_lens,
        example={'lang': batch['langs']},
    )

    # Default forward returns scalar loss
    out = pipe.model(seq2seq_batch)
    if isinstance(out, torch.Tensor) and out.ndim == 0:
        return out
    if hasattr(out, 'loss') and out.loss is not None:
        return out.loss
    raise RuntimeError(
        f'Unexpected model output type: {type(out)}. '
        'Expected scalar Tensor (loss) or object with .loss attribute.'
    )


# ── Training loop ─────────────────────────────────────────────────────────────
def main():
    manifest = os.path.join(args.data_dir, 'manifest.tsv')
    ds       = AmharicASRDataset(manifest)
    loader   = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    pipe  = load_omniasr(args.model_card)
    model = _attach_lora(pipe.model, args.lora_r, args.lora_alpha, args.lora_dropout,
                         resume_from=args.resume_from)
    pipe.model = model
    model.to(DEVICE)
    model.gradient_checkpointing_enable() if hasattr(model, 'gradient_checkpointing_enable') else None
    model.train()

    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01,
    )

    # Schedule total_steps spans only the remaining epochs (epochs - start_epoch).
    # On a fresh run start_epoch=0 so this equals the original total_steps.
    remaining_epochs = max(1, args.epochs - args.start_epoch)
    total_steps = math.ceil(len(loader) * remaining_epochs / args.grad_accum)
    if args.start_epoch > 0:
        # Resume mode: skip warmup, use a flat LR (the model is already past
        # the warmup phase; reapplying it would briefly destabilize the adapter).
        sched = torch.optim.lr_scheduler.ConstantLR(
            optim, factor=1.0, total_iters=total_steps,
        )
        print(f'Resume mode: ConstantLR @ {args.lr:.2e} for {total_steps} remaining steps', flush=True)
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(
            optim,
            max_lr=args.lr,
            total_steps=total_steps,
            pct_start=min(0.1, args.warmup_steps / max(1, total_steps)),
            anneal_strategy='cos',
        )

    log_csv = os.path.join(args.output_dir, 'train_log.csv')
    if not os.path.isfile(log_csv):
        with open(log_csv, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(['step', 'epoch', 'loss', 'lr', 'wallclock_sec'])

    step = 0
    t0   = time.time()
    nan_streak = 0
    per_epoch_eval_path = os.path.join(args.eval_dir, 'per_epoch_eval.csv')
    per_epoch_samples_path = os.path.join(args.eval_dir, 'per_epoch_samples.csv')
    os.makedirs(args.eval_dir, exist_ok=True)

    print(f'\n=== Training: {len(ds)} samples, {args.epochs} epoch(s), '
          f'{total_steps} optimizer steps total, '
          f'effective batch = {args.batch_size * args.grad_accum} ===\n', flush=True)

    for epoch in range(args.start_epoch, args.epochs):
        epoch_t0 = time.time()
        model.train()
        for i, batch in enumerate(loader):
            with torch.amp.autocast('cuda', dtype=DTYPE):
                loss = compute_loss(pipe, batch) / args.grad_accum

            # NaN/Inf guard — early stop if loss explodes for 50 consecutive steps
            loss_val = loss.item() * args.grad_accum
            if not (loss_val == loss_val) or loss_val == float('inf'):  # NaN or Inf
                nan_streak += 1
                if nan_streak >= 50:
                    raise RuntimeError(
                        f'Loss has been NaN/Inf for {nan_streak} consecutive steps. '
                        'Aborting training. Check learning rate, audio normalization, '
                        'and recent dataset changes.'
                    )
                optim.zero_grad(set_to_none=True)
                continue
            else:
                nan_streak = 0

            loss.backward()

            if (i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0,
                )
                optim.step()
                sched.step()
                optim.zero_grad(set_to_none=True)
                step += 1

                if step % args.log_every == 0:
                    lr_now = sched.get_last_lr()[0]
                    msg = (f'step {step}/{total_steps} epoch {epoch} '
                           f'loss {loss_val:.4f} lr {lr_now:.2e} '
                           f'elapsed {(time.time()-t0)/60:.1f} min')
                    print(msg, flush=True)
                    with open(log_csv, 'a', newline='', encoding='utf-8') as f:
                        csv.writer(f).writerow([
                            step, epoch, f'{loss_val:.4f}',
                            f'{lr_now:.6e}', f'{time.time()-t0:.1f}',
                        ])

                if args.save_every and step % args.save_every == 0:
                    ckpt_dir = os.path.join(args.output_dir, f'step_{step}')
                    model.save_pretrained(ckpt_dir)
                    print(f'  Saved step checkpoint: {ckpt_dir}', flush=True)

        # ─── End of epoch ──────────────────────────────────────────────────
        epoch_dir = os.path.join(args.output_dir, f'epoch_{epoch+1}')
        model.save_pretrained(epoch_dir)
        print(f'\n  Saved epoch checkpoint: {epoch_dir} '
              f'(epoch took {(time.time()-epoch_t0)/60:.1f} min)', flush=True)

        if args.eval_after_epoch:
            print(f'  Running per-epoch eval (n={args.eval_n_samples} per dataset)...',
                  flush=True)
            try:
                import eval_core
                eval_core.run_eval(
                    pipe,
                    n_samples=args.eval_n_samples,
                    lang=args.lang,
                    model_id=f'{args.model_card}+lora_epoch_{epoch+1}',
                    results_path=per_epoch_eval_path,
                    samples_path=per_epoch_samples_path,
                    epoch=epoch + 1,
                )
                model.train()
            except Exception as e:
                print(f'  WARN: per-epoch eval failed: {e}', flush=True)
                model.train()

        # Marker for the local sync poller to detect epoch completion
        print(f'EPOCH_{epoch+1}_DONE', flush=True)

    final = os.path.join(args.output_dir, 'final')
    model.save_pretrained(final)
    print(f'\n=== Training complete. Final adapter saved to {final} ===', flush=True)


if __name__ == '__main__':
    main()
