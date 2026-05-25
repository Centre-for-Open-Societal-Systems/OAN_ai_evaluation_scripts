#!/usr/bin/env python3
"""
Multi-Language LLM QA Benchmark — N Models × N Datasets

Datasets evaluated:
  - Amharic QA (59 samples)
  - English QA / SQuAD (10 samples)

Each model is evaluated against all datasets. Results are written to CSV
after each model×dataset evaluation (no data lost on crash).

Metrics:
  - F1:      Token overlap between prediction and reference (0-1, higher=better)
  - EM:      Exact Match — 1 only if prediction == reference exactly
  - chrF++:  Character + word n-gram overlap (0-1, higher=better)
  - CER:     Character Error Rate (0+, lower=better, 0=perfect)
  - NED:     Normalized Edit Distance (0-1, lower=better, 0=perfect)

Providers:
  - openrouter: Cloud API (set OPENROUTER_API_KEY in .env)
  - huggingface: Local GPU inference (pip install torch transformers)

Usage:
    pip install httpx sacrebleu editdistance python-dotenv
    python llm_eval.py
"""

import csv
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone

import editdistance
import httpx
from dotenv import load_dotenv
from sacrebleu import CHRF

# ── Load .env ────────────────────────────────────────────────────────────────
load_dotenv()

# ── Global config ────────────────────────────────────────────────────────────
PROVIDER       = 'openrouter'          # 'openrouter' or 'huggingface'
N_SAMPLES      = 10                    # default max samples per dataset (overridden per-dataset below)
TEMPERATURE    = 0.3
MAX_TOKENS     = 100
CSV_PATH       = 'results/llm_benchmark_results.csv'
SAMPLES_CSV    = 'results/llm_benchmark_samples.csv'

# HuggingFace-only settings (ignored for openrouter)
HF_DEVICE      = 'auto'               # 'auto', 'cuda', 'cpu'
HF_QUANTIZE    = 'none'               # 'none', '4bit', '8bit'

# ── Models to evaluate ───────────────────────────────────────────────────────
MODELS = [
    'qwen/qwen-2.5-7b-instruct',
    'qwen/qwen3.5-flash-02-23',
    'mistralai/mistral-small-24b-instruct-2501',
    'meta-llama/llama-3-8b-instruct',
    'google/gemma-2-9b-it',
    'google/gemma-4-26b-a4b-it',
]

# ── Datasets ─────────────────────────────────────────────────────────────────
DATASETS = [
    {
        'name': 'am:qa',
        'path': 'data/benchmarks/am/qa/amqa_test.json',
        'language': 'am',
        'max_samples': 50,
    },
    {
        'name': 'en:qa',
        'path': 'data/benchmarks/en/qa/squad_test.json',
        'language': 'en',
        'max_samples': 10,
    },
]

# ── Prompt templates ─────────────────────────────────────────────────────────
PROMPTS = {
    'am': {
        'with_context':    'አውድ: {context}\n\nጥያቄ: {question}\n\nበአጭሩ መልስ ስጥ (ከ1-5 ቃላት ብቻ): ',
        'without_context': 'ጥያቄ: {question}\n\nበአጭሩ መልስ ስጥ (ከ1-5 ቃላት ብቻ): ',
    },
    'en': {
        'with_context':    'Context: {context}\n\nQuestion: {question}\n\nAnswer in 1-5 words only: ',
        'without_context': 'Question: {question}\n\nAnswer in 1-5 words only: ',
    },
}

# ── CSV field names ──────────────────────────────────────────────────────────
CSV_FIELDS = [
    'Dataset', 'Model', 'N_Samples',
    'F1', 'EM', 'chrF++', 'CER', 'NED',
    'Timestamp',
]

SAMPLES_CSV_FIELDS = [
    'Dataset', 'Model', 'Question', 'REF', 'PRED',
    'F1', 'EM', 'CER', 'NED',
]


# ═════════════════════════════════════════════════════════════════════════════
# Metrics
# ═════════════════════════════════════════════════════════════════════════════

def _normalize(text):
    """Lowercase, strip, collapse whitespace."""
    return re.sub(r'\s+', ' ', text.lower().strip())


def calc_f1(pred, ref):
    """Token-overlap F1 score."""
    p_tok = _normalize(pred).split()
    r_tok = _normalize(ref).split()
    common = sum((Counter(p_tok) & Counter(r_tok)).values())
    if not p_tok or not r_tok or common == 0:
        return 0.0
    prec = common / len(p_tok)
    rec  = common / len(r_tok)
    return 2 * prec * rec / (prec + rec)


def calc_em(pred, ref):
    """Exact match (1.0 or 0.0)."""
    return 1.0 if _normalize(pred) == _normalize(ref) else 0.0


def calc_cer(pred, ref):
    """Character Error Rate (lower=better)."""
    if not ref:
        return 1.0 if pred else 0.0
    return editdistance.distance(pred, ref) / len(ref)


def calc_ned(pred, ref):
    """Normalized Edit Distance (0-1, lower=better)."""
    mx = max(len(pred), len(ref))
    if mx == 0:
        return 0.0
    return editdistance.distance(pred, ref) / mx


def calc_chrf(preds, refs):
    """Corpus-level chrF++ (higher=better)."""
    if not preds or not refs:
        return 0.0
    chrf = CHRF(word_order=2)
    return chrf.corpus_score(preds, [[r] for r in refs]).score / 100.0


# ═════════════════════════════════════════════════════════════════════════════
# Providers
# ═════════════════════════════════════════════════════════════════════════════

class OpenRouterProvider:
    """Cloud LLM inference via OpenRouter API."""

    def __init__(self):
        self.api_key = os.environ.get('OPENROUTER_API_KEY', '')
        if not self.api_key:
            print('ERROR: OPENROUTER_API_KEY not set in .env')
            sys.exit(1)

    def generate(self, prompt, model_id):
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json',
        }
        payload = {
            'model': model_id,
            'messages': [{'role': 'user', 'content': prompt}],
            'temperature': TEMPERATURE,
            'max_tokens': MAX_TOKENS,
        }

        for attempt in range(3):
            try:
                with httpx.Client(timeout=60) as client:
                    resp = client.post(
                        'https://openrouter.ai/api/v1/chat/completions',
                        headers=headers, json=payload,
                    )
                    resp.raise_for_status()
                    content = resp.json()['choices'][0]['message']['content']
                    return content.strip() if content else ''
            except (httpx.TimeoutException, httpx.HTTPError) as e:
                if attempt < 2:
                    time.sleep(2 ** attempt)
                else:
                    raise RuntimeError(f'API failed after 3 attempts: {e}')

    def close(self):
        pass


class HuggingFaceProvider:
    """Local LLM inference via HuggingFace transformers."""

    def __init__(self, model_id):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch

        if HF_DEVICE == 'auto':
            self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self._device = torch.device(HF_DEVICE)

        print(f'  Loading {model_id} on {self._device}...')
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or '[PAD]'

        load_kw = {'trust_remote_code': True}
        if HF_QUANTIZE in ('4bit', '8bit'):
            from transformers import BitsAndBytesConfig
            if HF_QUANTIZE == '4bit':
                load_kw['quantization_config'] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type='nf4',
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
            else:
                load_kw['quantization_config'] = BitsAndBytesConfig(load_in_8bit=True)
            load_kw['device_map'] = 'auto'
        elif self._device.type == 'cuda':
            load_kw['torch_dtype'] = torch.float16
            load_kw['device_map'] = 'auto'

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
        if 'device_map' not in load_kw:
            self.model = self.model.to(self._device)
        self.model.eval()

    def generate(self, prompt, model_id):
        with self._torch.inference_mode():
            inputs = self.tokenizer(
                prompt, return_tensors='pt', padding=True,
                truncation=True, max_length=512,
            )
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            gen_kw = {
                'max_new_tokens': MAX_TOKENS,
                'pad_token_id': self.tokenizer.pad_token_id,
            }
            if TEMPERATURE > 0:
                gen_kw['do_sample'] = True
                gen_kw['temperature'] = TEMPERATURE
                gen_kw['top_p'] = 0.9
            outputs = self.model.generate(**inputs, **gen_kw)
            input_len = inputs['input_ids'].shape[1]
            text = self.tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
            return text.strip()

    def close(self):
        import gc
        del self.model
        del self.tokenizer
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


# ═════════════════════════════════════════════════════════════════════════════
# Dataset loading
# ═════════════════════════════════════════════════════════════════════════════

def load_samples(ds_cfg):
    """Load samples from dataset JSON. Returns list of (question, context, answer)."""
    with open(ds_cfg['path'], encoding='utf-8') as f:
        data = json.load(f)

    samples = []
    for s in data['samples']:
        samples.append((
            s['input_text'],
            s.get('context'),
            s['expected_output'],
        ))

    max_n = ds_cfg.get('max_samples', N_SAMPLES)
    if max_n and max_n < len(samples):
        samples = samples[:max_n]

    return samples


def build_prompt(question, context, language):
    """Build prompt from templates."""
    tpl = PROMPTS.get(language, PROMPTS['en'])
    if context:
        return tpl['with_context'].replace('{context}', context).replace('{question}', question)
    return tpl['without_context'].replace('{question}', question)


# ═════════════════════════════════════════════════════════════════════════════
# CSV helpers
# ═════════════════════════════════════════════════════════════════════════════

def append_to_csv(path, fieldnames, row):
    """Append a single row to CSV, creating file + header if needed."""
    write_header = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        w.writerow(row)


# ═════════════════════════════════════════════════════════════════════════════
# Evaluation
# ═════════════════════════════════════════════════════════════════════════════

def evaluate(provider, model_id, ds_cfg):
    """Evaluate a model on a dataset. Returns aggregate row dict."""
    samples = load_samples(ds_cfg)
    language = ds_cfg['language']
    ds_name = ds_cfg['name']

    print(f'  Loaded {len(samples)} samples')

    f1_scores, em_scores, cer_scores, ned_scores = [], [], [], []
    all_preds, all_refs = [], []

    for i, (question, context, ref) in enumerate(samples):
        try:
            prompt = build_prompt(question, context, language)
            pred = provider.generate(prompt, model_id)
        except Exception as e:
            print(f'  [{i+1}/{len(samples)}] ERROR: {e}')
            pred = ''
            time.sleep(2)

        all_preds.append(pred)
        all_refs.append(ref)

        f1  = calc_f1(pred, ref)
        em  = calc_em(pred, ref)
        c   = calc_cer(pred, ref)
        ned = calc_ned(pred, ref)

        f1_scores.append(f1)
        em_scores.append(em)
        cer_scores.append(c)
        ned_scores.append(ned)

        status = 'EM!' if em == 1.0 else f'F1={f1:.3f}'
        print(f'  [{i+1}/{len(samples)}] {status} | pred={pred[:60]}')

        # Write per-sample CSV
        append_to_csv(SAMPLES_CSV, SAMPLES_CSV_FIELDS, {
            'Dataset': ds_name, 'Model': model_id,
            'Question': question, 'REF': ref, 'PRED': pred,
            'F1': round(f1, 4), 'EM': round(em, 4),
            'CER': round(c, 4), 'NED': round(ned, 4),
        })

    # Aggregate
    n = len(samples)
    avg = lambda xs: sum(xs) / len(xs) if xs else 0.0

    try:
        chrf = calc_chrf(all_preds, all_refs)
    except Exception as e:
        print(f'  chrF++ error: {e}')
        chrf = 0.0

    row = {
        'Dataset':   ds_name,
        'Model':     model_id,
        'N_Samples': n,
        'F1':        round(avg(f1_scores), 4),
        'EM':        round(avg(em_scores), 4),
        'chrF++':    round(chrf, 4),
        'CER':       round(avg(cer_scores), 4),
        'NED':       round(avg(ned_scores), 4),
        'Timestamp': datetime.now(timezone.utc).isoformat(),
    }

    print(f'\n  => F1={row["F1"]:.4f}  EM={row["EM"]:.4f}  '
          f'chrF++={row["chrF++"]:.4f}  CER={row["CER"]:.4f}  NED={row["NED"]:.4f}')

    return row


def _failed_row(ds_name, model_id, error_msg):
    """Create a CSV row for a failed evaluation."""
    return {
        'Dataset':   ds_name,
        'Model':     model_id,
        'N_Samples': 0,
        'F1': 0, 'EM': 0, 'chrF++': 0, 'CER': 1, 'NED': 1,
        'Timestamp': f'FAILED: {error_msg}',
    }


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    os.makedirs('results', exist_ok=True)

    print(f'Provider:  {PROVIDER}')
    print(f'Models:    {len(MODELS)}')
    print(f'Datasets:  {len(DATASETS)}')
    print(f'Samples:   {N_SAMPLES or "all"}')
    print()

    results = []

    # For openrouter, one client for all models
    if PROVIDER == 'openrouter':
        provider = OpenRouterProvider()

    for model_id in MODELS:
        # For huggingface, load model once, eval all datasets, then unload
        if PROVIDER == 'huggingface':
            try:
                provider = HuggingFaceProvider(model_id)
            except Exception as e:
                print(f'\nFAILED to load {model_id}: {e}')
                for ds_cfg in DATASETS:
                    append_to_csv(CSV_PATH, CSV_FIELDS,
                                  _failed_row(ds_cfg['name'], model_id, str(e)))
                continue

        for ds_cfg in DATASETS:
            print(f'\n{"="*60}')
            print(f'Model: {model_id}')
            print(f'Task:  {ds_cfg["name"]}')
            print(f'{"="*60}')

            try:
                row = evaluate(provider, model_id, ds_cfg)
            except Exception as e:
                print(f'FAILED: {e}')
                row = _failed_row(ds_cfg['name'], model_id, str(e))

            append_to_csv(CSV_PATH, CSV_FIELDS, row)
            results.append(row)

        if PROVIDER == 'huggingface':
            provider.close()

    if PROVIDER == 'openrouter':
        provider.close()

    # Print summary table
    print(f'\n{"="*70}')
    print(f'Results saved to: {CSV_PATH}')
    print(f'Per-sample results: {SAMPLES_CSV}')
    print(f'{"="*70}')

    if results:
        print(f'\n{"Model":<45} {"Task":<7} {"F1":<7} {"EM":<7} '
              f'{"chrF++":<8} {"CER":<7} {"NED":<7}')
        print('-' * 88)
        for row in results:
            print(f'{row["Model"]:<45} {row["Dataset"]:<7} '
                  f'{float(row["F1"]):<7.4f} {float(row["EM"]):<7.4f} '
                  f'{float(row["chrF++"]):<8.4f} {float(row["CER"]):<7.4f} '
                  f'{float(row["NED"]):<7.4f}')


if __name__ == '__main__':
    main()
