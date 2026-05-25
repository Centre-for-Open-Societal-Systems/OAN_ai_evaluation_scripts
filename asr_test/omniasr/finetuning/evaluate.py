#!/usr/bin/env python3
"""
OmniASR Amharic — Post-hoc Evaluation
=====================================

Loads a fine-tuned LoRA adapter on top of the base OmniASR model and runs
evaluation on FLEURS / chappM / ALFFA test splits. The actual eval logic
lives in `eval_core.py` so the same code is reused by `train.py` for
per-epoch evaluation during training.

Usage:
    python3 evaluate.py --ckpt_dir /data/finetune/ckpt/epoch_5 \
                        --output_dir /data/finetune/eval
"""

import argparse
import os

import torch

import eval_core


parser = argparse.ArgumentParser()
parser.add_argument('--ckpt_dir',   default='/data/finetune/ckpt/final')
parser.add_argument('--output_dir', default='/data/finetune/eval')
parser.add_argument('--model_card', default='omniASR_LLM_7B_v2')
parser.add_argument('--n_samples',  type=int, default=500)
parser.add_argument('--lang',       default='amh_Ethi')
args = parser.parse_args()


def load_pipe_with_adapter(model_card, ckpt_dir):
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
    pipe = ASRInferencePipeline(model_card=model_card)

    if ckpt_dir and os.path.isdir(ckpt_dir):
        try:
            from peft import PeftModel
            pipe.model = PeftModel.from_pretrained(pipe.model, ckpt_dir)
            pipe.model.eval()
            print(f'Loaded LoRA adapter from {ckpt_dir}')
        except Exception as e:
            print(f'WARN: could not load adapter from {ckpt_dir}: {e}')
            print('       Continuing with base model only.')
    else:
        print(f'No adapter found at {ckpt_dir} — evaluating base model.')
    return pipe


def main():
    print(f'Device: {"cuda" if torch.cuda.is_available() else "cpu"}')
    pipe = load_pipe_with_adapter(args.model_card, args.ckpt_dir)
    model_id = f'{args.model_card}+lora' if os.path.isdir(args.ckpt_dir) else args.model_card

    os.makedirs(args.output_dir, exist_ok=True)
    results_path = os.path.join(args.output_dir, 'eval_results.csv')
    samples_path = os.path.join(args.output_dir, 'eval_samples.csv')

    eval_core.run_eval(
        pipe,
        n_samples=args.n_samples,
        lang=args.lang,
        model_id=model_id,
        results_path=results_path,
        samples_path=samples_path,
    )

    print(f'\n=== Done. Results: {results_path} ===')


if __name__ == '__main__':
    main()
