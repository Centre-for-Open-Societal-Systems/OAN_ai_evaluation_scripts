#!/usr/bin/env python3
"""
Shared evaluation core — used by both `evaluate.py` (post-hoc) and `train.py`
(per-epoch). Takes a live `ASRInferencePipeline`, runs it on FLEURS / chappM /
ALFFA test splits, and returns per-dataset WER/CER.

Keeping the dataset configs + sample-loaders in one place avoids the
~5-min cost of reloading the 29 GB model just to evaluate after each epoch.
"""

import csv
import importlib.util
import io
import os
import subprocess
import tempfile
import time

import librosa
import numpy as np
import soundfile as sf
from datasets import load_dataset
from jiwer import cer, wer

ALFFA_DIR = '/workspace/ALFFA_PUBLIC/ASR/AMHARIC/data/test'
TARGET_SR = 16_000

# ── Datasets ──────────────────────────────────────────────────────────────────
DATASETS = [
    {
        'name':         'google/fleurs (am_et) test',
        'loader':       'hf',
        'hf_name':      'google/fleurs',
        'hf_config':    'am_et',
        'split':        'test',
        'audio_fields': ['audio'],
        'text_fields':  ['transcription', 'raw_transcription', 'sentence', 'text'],
    },
    {
        'name':         'chappM/amharic-bdu-asr test',
        'loader':       'hf',
        'hf_name':      'chappM/amharic-bdu-asr',
        'hf_config':    None,
        'split':        'test',
        'audio_fields': ['audio'],
        'text_fields':  ['sentence', 'transcript', 'transcription', 'text'],
    },
    {
        'name':   'ALFFA_PUBLIC/amharic-test',
        'loader': 'alffa',
    },
]


def _load_normalizer():
    for p in [
        '/app/amharic_asr_normalizer.py',
        os.path.join(os.path.dirname(__file__), 'amharic_asr_normalizer.py'),
    ]:
        if os.path.isfile(p):
            spec = importlib.util.spec_from_file_location('amharic_asr_normalizer', p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.normalize_for_asr
    return lambda t: t


_normalize = _load_normalizer()


def _ensure_alffa():
    if os.path.isdir(ALFFA_DIR):
        return True
    try:
        subprocess.run(
            ['git', 'clone', '--no-checkout', '--depth', '1', '--filter=blob:none',
             'https://github.com/besacier/ALFFA_PUBLIC.git', '/workspace/ALFFA_PUBLIC'],
            check=True,
        )
        subprocess.run(['git', '-C', '/workspace/ALFFA_PUBLIC',
                        'sparse-checkout', 'init'], check=True)
        subprocess.run(['git', '-C', '/workspace/ALFFA_PUBLIC',
                        'sparse-checkout', 'set', 'ASR/AMHARIC/data/test'], check=True)
        subprocess.run(['git', '-C', '/workspace/ALFFA_PUBLIC', 'checkout'], check=True)
        return True
    except Exception as e:
        print(f'ALFFA clone failed: {e}')
        return False


def _load_hf_samples(cfg, n):
    splits = [cfg['split'], 'test', 'validation']
    ds, last = None, None
    for sp in splits:
        try:
            kwargs = dict(split=sp, streaming=True, trust_remote_code=True)
            if cfg.get('hf_config'):
                kwargs['name'] = cfg['hf_config']
            ds = load_dataset(cfg['hf_name'], **kwargs)
            break
        except Exception as e:
            last = e
    if ds is None:
        raise RuntimeError(f'Could not load {cfg["hf_name"]}: {last}')

    out = []
    for row in ds.take(n * 2):
        if len(out) >= n:
            break
        text = next((row.get(f) for f in cfg['text_fields']
                     if isinstance(row.get(f), str) and row.get(f).strip()), None)
        audio = next((row.get(f) for f in cfg['audio_fields']
                      if row.get(f) is not None), None)
        if text and audio:
            out.append({'audio': audio, 'text': text})
    return out


def _load_alffa_samples(n):
    if not _ensure_alffa():
        return []
    text_file = os.path.join(ALFFA_DIR, 'text')
    transcripts = {}
    with open(text_file, encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                transcripts[parts[0]] = parts[1]
    wav_map = {}
    for root, _, files in os.walk(ALFFA_DIR):
        for fn in files:
            if fn.lower().endswith('.wav'):
                wav_map[os.path.splitext(fn)[0]] = os.path.join(root, fn)

    out = []
    for utt_id, t in transcripts.items():
        if len(out) >= n:
            break
        wp = wav_map.get(utt_id)
        if not wp:
            continue
        try:
            arr, sr = sf.read(wp)
            out.append({'audio': {'array': arr, 'sampling_rate': sr}, 'text': t})
        except Exception:
            continue
    return out


def _load_samples(cfg, n):
    if cfg['loader'] == 'alffa':
        return _load_alffa_samples(n)
    return _load_hf_samples(cfg, n)


def _get_audio(audio_obj):
    if isinstance(audio_obj, dict):
        arr = np.asarray(audio_obj['array'], dtype=np.float32)
        sr = int(audio_obj.get('sampling_rate', TARGET_SR))
    elif isinstance(audio_obj, (bytes, bytearray)):
        arr, sr = sf.read(io.BytesIO(audio_obj))
        arr = np.asarray(arr, dtype=np.float32)
    else:
        raise ValueError(f'Unsupported audio: {type(audio_obj)}')
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if sr != TARGET_SR:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=TARGET_SR)
    return arr.astype(np.float32), TARGET_SR


def _transcribe(pipe, arr, sr, lang):
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        path = tmp.name
        sf.write(path, arr, sr)
    try:
        out = pipe.transcribe([path], lang=[lang], batch_size=1)
        return out[0].strip() if out else ''
    finally:
        os.unlink(path)


def run_eval(pipe, *, n_samples=500, lang='amh_Ethi', model_id='omniASR_LLM_7B_v2',
             results_path=None, samples_path=None, epoch=None):
    """
    Run evaluation across DATASETS using the provided live pipeline.

    Args:
        pipe: live ASRInferencePipeline (with adapter loaded if applicable)
        n_samples: per-dataset sample cap
        lang: language token to pass to transcribe()
        model_id: identifier written into the CSV's Model column
        results_path: append per-dataset results to this CSV (created if missing)
        samples_path: append per-sample results to this CSV (created if missing)
        epoch: optional epoch number — added as an extra column when provided

    Returns:
        list of dicts with keys: Dataset, WER, CER, Avg Latency (sec), Avg RTF, N Samples
    """
    # Set the inner model to eval mode while we transcribe, then restore train
    inner_was_training = pipe.model.training
    pipe.model.eval()

    # The omnilingual_asr pipeline's `_apply_model` does
    #   isinstance(self.model, Wav2Vec2LlamaModel)
    # which fails when our model is a `peft.PeftModel` wrapper. Temporarily
    # swap pipe.model to the underlying Wav2Vec2LlamaModel — LoRA-wrapped
    # Linears live inside it as nested modules, so they still apply during
    # the inference forward pass. We restore the PeftModel wrapper in the
    # finally block so subsequent training sees its trainable adapter.
    _peft_outer = None
    try:
        from peft import PeftModel as _PeftModel
        if isinstance(pipe.model, _PeftModel):
            _peft_outer = pipe.model
            pipe.model = pipe.model.base_model.model
    except ImportError:
        pass

    base_fields = ['Dataset', 'Model', 'Type', 'WER', 'CER',
                   'Avg Latency (sec)', 'Avg RTF', 'N Samples', 'Status']
    if epoch is not None:
        result_fields = ['Epoch'] + base_fields
    else:
        result_fields = base_fields
    sample_fields = (['Epoch'] if epoch is not None else []) + [
        'Dataset', 'Sample_Index', 'ref', 'prediction',
        'Sample_WER', 'Sample_CER', 'Latency (sec)',
    ]

    def _append(path, fields, row):
        if not path:
            return
        new = not os.path.isfile(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerow(row)

    summary_rows = []
    try:
        for cfg in DATASETS:
            ds_name = cfg['name']
            print(f'  [eval] {ds_name}', flush=True)
            try:
                samples = _load_samples(cfg, n_samples)
            except Exception as e:
                print(f'    ERROR loading samples: {e}', flush=True)
                row = {
                    'Dataset': ds_name, 'Model': model_id, 'Type': 'omniasr-ft',
                    'WER': '', 'CER': '', 'Avg Latency (sec)': '', 'Avg RTF': '',
                    'N Samples': 0, 'Status': f'ERROR: {e}',
                }
                if epoch is not None:
                    row['Epoch'] = epoch
                _append(results_path, result_fields, row)
                summary_rows.append(row)
                continue

            refs, preds, lats = [], [], []
            total_audio_sec = 0.0

            for i, s in enumerate(samples):
                try:
                    arr, sr = _get_audio(s['audio'])
                    ref = _normalize(s['text'])
                    t0 = time.time()
                    pred = _transcribe(pipe, arr, sr, lang)
                    lat = time.time() - t0
                    pred = _normalize(pred)

                    refs.append(ref); preds.append(pred); lats.append(lat)
                    total_audio_sec += len(arr) / sr

                    sw = wer(ref, pred) if ref else 0.0
                    sc = cer(ref, pred) if ref else 0.0
                    sample_row = {
                        'Dataset': ds_name, 'Sample_Index': i,
                        'ref': ref, 'prediction': pred,
                        'Sample_WER': f'{sw:.4f}', 'Sample_CER': f'{sc:.4f}',
                        'Latency (sec)': f'{lat:.4f}',
                    }
                    if epoch is not None:
                        sample_row['Epoch'] = epoch
                    _append(samples_path, sample_fields, sample_row)
                except Exception as e:
                    print(f'    sample {i} error: {e}', flush=True)

            if refs:
                row = {
                    'Dataset': ds_name, 'Model': model_id, 'Type': 'omniasr-ft',
                    'WER': f'{wer(refs, preds):.4f}',
                    'CER': f'{cer(refs, preds):.4f}',
                    'Avg Latency (sec)': f'{sum(lats)/len(lats):.4f}',
                    'Avg RTF': (f'{sum(lats)/total_audio_sec:.4f}'
                                if total_audio_sec > 0 else ''),
                    'N Samples': len(refs), 'Status': 'OK',
                }
                if epoch is not None:
                    row['Epoch'] = epoch
                _append(results_path, result_fields, row)
                print(f'    WER={row["WER"]} CER={row["CER"]} '
                      f'lat={row["Avg Latency (sec)"]}s n={row["N Samples"]}', flush=True)
                summary_rows.append(row)
            else:
                row = {
                    'Dataset': ds_name, 'Model': model_id, 'Type': 'omniasr-ft',
                    'WER': '', 'CER': '', 'Avg Latency (sec)': '', 'Avg RTF': '',
                    'N Samples': 0, 'Status': 'no samples',
                }
                if epoch is not None:
                    row['Epoch'] = epoch
                _append(results_path, result_fields, row)
                summary_rows.append(row)
    finally:
        if _peft_outer is not None:
            pipe.model = _peft_outer
        if inner_was_training:
            pipe.model.train()

    return summary_rows
