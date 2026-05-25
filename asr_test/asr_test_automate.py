#!/usr/bin/env python3
"""
Amharic ASR Sequential Benchmark — 4 Models x 4 Datasets

Datasets evaluated:
  - shunyalabs/amharic-speech-dataset
  - KYAGABA/combined_amharic_speech_dataset
  - google/fleurs (am_et — Amharic Ethiopia)
  - ALFFA_PUBLIC — Amharic test set (cloned from GitHub)

Each model is loaded once and evaluated against all 4 datasets before
being unloaded (16 rows total).

Usage:
    pip install transformers datasets[audio]==2.18.0 jiwer librosa soundfile torch torchaudio sentencepiece
    python asr_test_automate.py
"""

import subprocess
import sys
import os
import time
import csv
import io
import gc

import torch
import numpy as np
import soundfile as sf
import librosa
from datasets import load_dataset
from transformers import pipeline, AutoProcessor, AutoModelForSpeechSeq2Seq
from jiwer import wer, cer

# ── Global config ────────────────────────────────────────────────────────────
N_SAMPLES      = 50
CSV_PATH       = '/workspace/asr_benchmark_results_new.csv'
SAMPLES_CSV_PATH = '/workspace/asr_benchmark_samples_new.csv'
ALFFA_TEST_DIR = '/workspace/ALFFA_PUBLIC/ASR/AMHARIC/data/test'
DEVICE         = 0 if torch.cuda.is_available() else -1

print(f'Device: {"GPU (cuda:0)" if DEVICE == 0 else "CPU"}')


# ═══════════════════════════════════════════════════════════════════════════════
# Step 1: Clone ALFFA test data (sparse checkout)
# ═══════════════════════════════════════════════════════════════════════════════

def clone_alffa():
    if os.path.isdir(ALFFA_TEST_DIR):
        print('ALFFA_PUBLIC already present — skipping clone.')
        return

    print('Cloning ALFFA_PUBLIC (sparse — only AMHARIC test set)...')
    subprocess.run(
        ['git', 'clone', '--no-checkout', '--depth', '1', '--filter=blob:none',
         'https://github.com/besacier/ALFFA_PUBLIC.git', '/workspace/ALFFA_PUBLIC'],
        check=True,
    )
    subprocess.run(['git', '-C', '/workspace/ALFFA_PUBLIC', 'sparse-checkout', 'init'], check=True)
    subprocess.run(['git', '-C', '/workspace/ALFFA_PUBLIC', 'sparse-checkout', 'set',
                    'ASR/AMHARIC/data/test'], check=True)
    subprocess.run(['git', '-C', '/workspace/ALFFA_PUBLIC', 'checkout'], check=True)
    print('ALFFA_PUBLIC cloned.')

    text_file = os.path.join(ALFFA_TEST_DIR, 'text')
    if os.path.isfile(text_file):
        print('ALFFA text file found — ready.')
    else:
        print('WARNING: ALFFA text file not found. Check clone output above.')


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset & model configs
# ═══════════════════════════════════════════════════════════════════════════════

DATASETS = [
    {
        'name':         'shunyalabs/amharic-speech-dataset',
        'loader':       'hf',
        'hf_name':      'shunyalabs/amharic-speech-dataset',
        'hf_config':    None,
        'split':        'train',
        'audio_fields': ['audio'],
        'text_fields':  ['sentence', 'transcript', 'text'],
    },
    {
        'name':         'KYAGABA/combined_amharic_speech_dataset',
        'loader':       'hf',
        'hf_name':      'KYAGABA/combined_amharic_speech_dataset',
        'hf_config':    None,
        'split':        'train',
        'audio_fields': ['audio'],
        'text_fields':  ['transcription', 'sentence', 'transcript', 'text'],
    },
    {
        'name':         'google/fleurs (am_et)',
        'loader':       'hf',
        'hf_name':      'google/fleurs',
        'hf_config':    'am_et',
        'split':        'test',
        'audio_fields': ['audio'],
        'text_fields':  ['transcription', 'raw_transcription', 'text', 'sentence'],
    },
    {
        'name':   'ALFFA_PUBLIC/amharic-test',
        'loader': 'alffa',
    },
]

MODELS = [
    # ('agkphysics/wav2vec2-large-xlsr-53-amharic',      'wav2vec2'),   # already tested
    # ('facebook/seamless-m4t-v2-large',                 'seamless'),   # already tested
    # ('badrex/w2v-bert-2.0-amharic-asr',                'wav2vec2'),   # already tested
    # ('b1n1yam/shook-tiny-amharic-stage2-polish',       'wav2vec2'),   # already tested
    ('b1n1yam/shook-medium-amharic-2k',                'whisper'),
    ('badrex/Ethio-ASR-multilingual-1B',               'wav2vec2'),
]


# ═══════════════════════════════════════════════════════════════════════════════
# CSV helpers
# ═══════════════════════════════════════════════════════════════════════════════

CSV_FIELDS = [
    'Dataset', 'Model', 'Type', 'WER', 'CER',
    'Avg Latency (sec)', 'Avg RTF', 'N Samples',
    'Status', 'REF', 'PRED',
]


SAMPLES_CSV_FIELDS = [
    'Dataset', 'Model', 'Type', 'Sample_Index', 'ref', 'prediction',
    'Sample_WER', 'Sample_CER', 'Latency (sec)', 'RTF',
]


def _ensure_samples_csv_header():
    if not os.path.exists(SAMPLES_CSV_PATH):
        with open(SAMPLES_CSV_PATH, 'w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=SAMPLES_CSV_FIELDS).writeheader()


def append_sample_to_csv(row_dict):
    _ensure_samples_csv_header()
    with open(SAMPLES_CSV_PATH, 'a', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=SAMPLES_CSV_FIELDS).writerow(row_dict)


def _ensure_csv_header():
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()


def append_to_csv(row_dict):
    _ensure_csv_header()
    with open(CSV_PATH, 'a', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row_dict)


def _failed_row(ds_name, model_id, model_type, error_msg):
    return {
        'Dataset':           ds_name,
        'Model':             model_id,
        'Type':              model_type,
        'WER':               '',
        'CER':               '',
        'Avg Latency (sec)': '',
        'Avg RTF':           '',
        'N Samples':         0,
        'Status':            error_msg,
        'REF':               '',
        'PRED':              '',
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Audio helper
# ═══════════════════════════════════════════════════════════════════════════════

def get_audio_array(audio):
    """
    Accept a HuggingFace audio dict or raw bytes.
    Returns (numpy_float32_array, sample_rate) resampled to 16 kHz.
    """
    TARGET_SR = 16_000

    if isinstance(audio, dict):
        arr = audio.get('array')
        sr  = audio.get('sampling_rate', TARGET_SR)
        if arr is None:
            raw = audio.get('bytes') or audio.get('path')
            arr, sr = sf.read(io.BytesIO(raw) if isinstance(raw, (bytes, bytearray)) else raw)
    elif isinstance(audio, (bytes, bytearray)):
        arr, sr = sf.read(io.BytesIO(audio))
    else:
        raise ValueError(f'Unknown audio format: {type(audio)}')

    arr = np.array(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)          # stereo -> mono
    if sr != TARGET_SR:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR
    return arr, sr


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset loaders
# ═══════════════════════════════════════════════════════════════════════════════

def _load_hf_samples(ds_cfg, n):
    hf_name        = ds_cfg['hf_name']
    hf_config      = ds_cfg.get('hf_config')
    splits_to_try  = [ds_cfg['split'], 'train', 'validation']
    audio_fields   = ds_cfg['audio_fields']
    text_fields    = ds_cfg['text_fields']

    ds       = None
    last_err = None

    for split in splits_to_try:
        if ds is not None:
            break
        try:
            kwargs = dict(split=split, streaming=True, trust_remote_code=True)
            if hf_config:
                kwargs['name'] = hf_config
            ds = load_dataset(hf_name, **kwargs)
        except Exception as e:
            last_err = e

    if ds is None:
        raise RuntimeError(f'Could not load {hf_name}: {last_err}')

    raw_samples = list(ds.take(n * 2))  # take extra in case some have missing fields

    samples = []
    for row in raw_samples:
        if len(samples) >= n:
            break
        text  = next((row.get(f) for f in text_fields  if row.get(f)),            None)
        audio = next((row.get(f) for f in audio_fields if row.get(f) is not None), None)
        if text is None or audio is None:
            continue
        samples.append({'audio': audio, 'text': text})

    if not samples:
        raise RuntimeError(
            f'No usable samples found in {hf_name} '
            f'(splits tried: {splits_to_try}, '
            f'audio fields: {audio_fields}, text fields: {text_fields}). '
            'Check field names against the actual dataset schema.'
        )

    return samples


def _load_alffa_samples(n):
    text_file = os.path.join(ALFFA_TEST_DIR, 'text')
    if not os.path.isfile(text_file):
        raise FileNotFoundError(
            f'ALFFA text file not found at {text_file}. '
            'Did the ALFFA clone step succeed?'
        )

    transcripts = {}
    with open(text_file, encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                transcripts[parts[0]] = parts[1]

    wav_map = {}
    for root, _, files in os.walk(ALFFA_TEST_DIR):
        for fname in files:
            if fname.lower().endswith('.wav'):
                utt_id = os.path.splitext(fname)[0]
                wav_map[utt_id] = os.path.join(root, fname)

    samples = []
    for utt_id, transcript in transcripts.items():
        if len(samples) >= n:
            break
        wav_path = wav_map.get(utt_id)
        if wav_path is None:
            continue
        try:
            arr, sr = sf.read(wav_path)
            samples.append({
                'audio': {'array': arr, 'sampling_rate': sr},
                'text':  transcript,
            })
        except Exception:
            continue

    if not samples:
        raise RuntimeError(
            f'ALFFA: no samples loaded. '
            f'Found {len(transcripts)} transcripts and {len(wav_map)} WAV files. '
            'Check that WAV filename stems match utterance IDs in the text file.'
        )
    return samples


def load_samples(ds_cfg, n=N_SAMPLES):
    if ds_cfg['loader'] == 'alffa':
        return _load_alffa_samples(n)
    return _load_hf_samples(ds_cfg, n)


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline builder
# ═══════════════════════════════════════════════════════════════════════════════

def build_pipeline(model_id, model_type):
    common = dict(
        task='automatic-speech-recognition',
        model=model_id,
        device=DEVICE,
    )
    if model_type == 'wav2vec2':
        pipe = pipeline(**common)
    elif model_type == 'whisper':
        pipe = pipeline(
            **common,
            generate_kwargs={'language': 'am', 'task': 'transcribe'},
        )
    elif model_type == 'seamless':
        try:
            pipe = pipeline(**common, tgt_lang='amh')
        except Exception as e1:
            print(f'    seamless pipeline() failed: {e1}')
            print(f'    Trying with AutoProcessor...')
            processor = AutoProcessor.from_pretrained(model_id)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id)
            if DEVICE >= 0:
                model = model.to(f'cuda:{DEVICE}')
            pipe = pipeline(
                task='automatic-speech-recognition',
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
                device=DEVICE,
                tgt_lang='amh',
            )
    else:
        raise ValueError(f'Unknown model_type: {model_type}')
    return pipe


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate(pipe, samples, model_type):
    refs, preds, latencies, rtfs = [], [], [], []
    sr = 16_000

    for i, sample in enumerate(samples):
        audio = sample['audio']
        ref   = sample['text']
        try:
            arr, audio_sr = get_audio_array(audio)
            duration = librosa.get_duration(y=arr, sr=sr)

            t0 = time.perf_counter()
            result = pipe(arr)
            elapsed = time.perf_counter() - t0

            pred = (result['text'] if isinstance(result, dict) else result[0]['text']).strip()

            refs.append(ref)
            preds.append(pred)
            latencies.append(elapsed)
            rtfs.append(elapsed / duration if duration > 0 else 0.0)

        except Exception as sample_err:
            print(f'      [sample {i+1}/{len(samples)}] ERROR: {sample_err}')

    if not refs:
        raise RuntimeError(
            f'All {len(samples)} samples failed inference — no predictions produced.'
        )

    return {
        'wer':         round(wer(refs, preds), 4),
        'cer':         round(cer(refs, preds), 4),
        'avg_latency': round(sum(latencies) / len(latencies), 4),
        'avg_rtf':     round(sum(rtfs) / len(rtfs), 4),
        'n_samples':   len(refs),
        'refs':        refs,
        'preds':       preds,
        'latencies':   latencies,
        'rtfs':        rtfs,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Main benchmark loop
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    clone_alffa()

    # Remove old results
    if os.path.exists(CSV_PATH):
        os.remove(CSV_PATH)
    if os.path.exists(SAMPLES_CSV_PATH):
        os.remove(SAMPLES_CSV_PATH)

    SEP  = '=' * 72
    SEP2 = '-' * 60

    total_models   = len(MODELS)
    total_datasets = len(DATASETS)

    for idx_m, (model_id, model_type) in enumerate(MODELS, 1):
        print(f'\n{SEP}')
        print(f'[{idx_m}/{total_models}] MODEL: {model_id}  ({model_type})')
        print(SEP)

        pipe             = None
        model_load_error = None

        try:
            print('  Loading model...')
            pipe = build_pipeline(model_id, model_type)
            print('  Pipeline ready.')
        except Exception as e:
            model_load_error = f'FAILED (model load): {type(e).__name__}: {e}'
            print(f'  {model_load_error}')

        try:
            for idx_d, ds_cfg in enumerate(DATASETS, 1):
                ds_name = ds_cfg['name']
                print(f'\n  {SEP2}')
                print(f'  [{idx_d}/{total_datasets}] Dataset: {ds_name}')
                print(f'  {SEP2}')

                if model_load_error:
                    append_to_csv(_failed_row(ds_name, model_id, model_type, model_load_error))
                    print('    Skipped (model failed to load). Row written to CSV.')
                    continue

                try:
                    print('    Loading samples...')
                    samples = load_samples(ds_cfg, N_SAMPLES)
                    print(f'    Loaded {len(samples)} samples.')

                    print('    Running inference...')
                    metrics = evaluate(pipe, samples, model_type)

                    append_to_csv({
                        'Dataset':           ds_name,
                        'Model':             model_id,
                        'Type':              model_type,
                        'WER':               metrics['wer'],
                        'CER':               metrics['cer'],
                        'Avg Latency (sec)': metrics['avg_latency'],
                        'Avg RTF':           metrics['avg_rtf'],
                        'N Samples':         metrics['n_samples'],
                        'Status':            'OK',
                        'REF':               str(metrics['refs']),
                        'PRED':              str(metrics['preds']),
                    })

                    # Write per-sample rows
                    for si in range(metrics['n_samples']):
                        r = metrics['refs'][si]
                        p = metrics['preds'][si]
                        try:
                            sw = round(wer([r], [p]), 4)
                            sc = round(cer([r], [p]), 4)
                        except Exception:
                            sw, sc = '', ''
                        append_sample_to_csv({
                            'Dataset':      ds_name,
                            'Model':        model_id,
                            'Type':         model_type,
                            'Sample_Index': si + 1,
                            'ref':          r,
                            'prediction':   p,
                            'Sample_WER':   sw,
                            'Sample_CER':   sc,
                            'Latency (sec)': round(metrics['latencies'][si], 4),
                            'RTF':          round(metrics['rtfs'][si], 4),
                        })

                    print(
                        f"    WER={metrics['wer']:.4f}  CER={metrics['cer']:.4f}  "
                        f"Latency={metrics['avg_latency']:.3f}s  RTF={metrics['avg_rtf']:.3f}  "
                        f"N={metrics['n_samples']}  -> OK"
                    )

                except Exception as e:
                    err = f'FAILED: {type(e).__name__}: {e}'
                    print(f'    {err}')
                    append_to_csv(_failed_row(ds_name, model_id, model_type, err))
                    print('    Failure recorded in CSV.')

        finally:
            if pipe is not None:
                try:
                    del pipe.model
                except Exception:
                    pass
                del pipe
                pipe = None
            gc.collect()
            torch.cuda.empty_cache()
            print(f'\n  [{idx_m}/{total_models}] GPU memory released.')

    print(f'\n{SEP}')
    print('Benchmark complete!')
    print(f'Results saved to: {os.path.abspath(CSV_PATH)}')
    print(SEP)


if __name__ == '__main__':
    main()
