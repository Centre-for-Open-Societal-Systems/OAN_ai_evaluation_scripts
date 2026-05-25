#!/usr/bin/env python3
"""
Backfill eval for epochs whose inline per-epoch eval failed during training
(the original training process had a buggy `eval_core` cached in sys.modules
before we patched the PeftModel-unwrap fix).

This script:
  1. Loads the base OmniASR model ONCE (saves ~5 min vs running evaluate.py
     separately for each epoch)
  2. Performs the same fairseq2.Linear → torch.nn.Linear swap that train.py
     does (the saved adapters target the swapped Linears by name)
  3. Loads multiple adapters into the same PeftModel, named by epoch
  4. For each adapter, switches to it via `set_adapter(...)` and runs
     `eval_core.run_eval` against FLEURS / chappM / ALFFA test splits
  5. Appends rows to a backfill CSV with the same schema as
     `per_epoch_eval.csv` so they can be merged downstream.

Usage:
    python3 eval_backfill.py --epochs 1,2 \
        --ckpt_root /data/finetune/ckpt \
        --output_dir /data/finetune/eval

Output:
    /data/finetune/eval/per_epoch_eval_backfill.csv
    /data/finetune/eval/per_epoch_samples_backfill.csv
"""

import argparse
import os
import sys

# Make sibling imports work when run inside the docker image (/app)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import eval_core


parser = argparse.ArgumentParser()
parser.add_argument('--epochs',     default='1,2',
                    help='Comma-separated list of epoch numbers to evaluate')
parser.add_argument('--ckpt_root',  default='/data/finetune/ckpt')
parser.add_argument('--output_dir', default='/data/finetune/eval')
parser.add_argument('--model_card', default='omniASR_LLM_7B_v2')
parser.add_argument('--n_samples',  type=int, default=500)
parser.add_argument('--lang',       default='amh_Ethi')
args = parser.parse_args()


def _swap_fairseq2_linears(model):
    """Same swap train.py does — needed because saved adapters target the
    swapped torch.nn.Linear modules by qualified name."""
    try:
        from fairseq2.nn import Linear as Fs2Linear
    except ImportError:
        return 0
    swapped = 0
    for parent_name, parent in model.named_modules():
        if 'encoder' in parent_name.lower() or 'wav2vec' in parent_name.lower():
            continue
        for child_name, child in list(parent.named_children()):
            if isinstance(child, Fs2Linear):
                in_dim = getattr(child, 'input_dim', None) or child.weight.shape[1]
                out_dim = getattr(child, 'output_dim', None) or child.weight.shape[0]
                has_bias = getattr(child, 'bias', None) is not None
                new = torch.nn.Linear(in_dim, out_dim, bias=has_bias)
                with torch.no_grad():
                    new.weight.copy_(child.weight)
                    if has_bias:
                        new.bias.copy_(child.bias)
                new = new.to(dtype=child.weight.dtype, device=child.weight.device)
                setattr(parent, child_name, new)
                swapped += 1
    return swapped


def main():
    epochs = [int(e.strip()) for e in args.epochs.split(',') if e.strip()]
    print(f'Will eval epochs: {epochs}')

    # Verify all adapter dirs exist before loading
    adapter_dirs = {ep: os.path.join(args.ckpt_root, f'epoch_{ep}') for ep in epochs}
    for ep, d in adapter_dirs.items():
        if not os.path.isdir(d):
            sys.exit(f'ERROR: adapter dir not found: {d}')

    # Step 1: load base model once
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
    print(f'Loading base {args.model_card}...')
    pipe = ASRInferencePipeline(model_card=args.model_card)
    print('Base model loaded.')

    # Step 2: swap fairseq2 Linears
    n = _swap_fairseq2_linears(pipe.model)
    print(f'Swapped {n} fairseq2.Linear → torch.nn.Linear (decoder side)')

    # Step 3: attach the first adapter, then load the rest as additional adapters
    from peft import PeftModel
    first_ep = epochs[0]
    peft_model = PeftModel.from_pretrained(
        pipe.model, adapter_dirs[first_ep],
        adapter_name=f'epoch_{first_ep}', is_trainable=False,
    )
    print(f'Loaded adapter epoch_{first_ep}')
    for ep in epochs[1:]:
        peft_model.load_adapter(adapter_dirs[ep],
                                 adapter_name=f'epoch_{ep}', is_trainable=False)
        print(f'Loaded adapter epoch_{ep}')

    pipe.model = peft_model
    pipe.model.eval()

    os.makedirs(args.output_dir, exist_ok=True)
    results_path = os.path.join(args.output_dir, 'per_epoch_eval_backfill.csv')
    samples_path = os.path.join(args.output_dir, 'per_epoch_samples_backfill.csv')

    # Step 4: switch active adapter and run eval per epoch
    for ep in epochs:
        adapter_name = f'epoch_{ep}'
        print(f'\n========== Evaluating {adapter_name} ==========')
        peft_model.set_adapter(adapter_name)
        eval_core.run_eval(
            pipe,
            n_samples=args.n_samples,
            lang=args.lang,
            model_id=f'{args.model_card}+lora_{adapter_name}',
            results_path=results_path,
            samples_path=samples_path,
            epoch=ep,
        )

    print(f'\n=== Backfill complete ===')
    print(f'Results: {results_path}')


if __name__ == '__main__':
    main()
