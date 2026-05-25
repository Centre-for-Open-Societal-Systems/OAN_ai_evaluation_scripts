#!/usr/bin/env python3
"""
Azure Speech Services — Amharic ASR Benchmark

Tests Azure's paid ASR service (am-ET locale) against the same 4 datasets
used in the open-source ASR benchmark, using the same metrics.

Requires:
    AZURE_SPEECH_KEY    — Azure Speech Services API key
    AZURE_SPEECH_REGION — Azure region (e.g., eastus)

Usage:
    pip install azure-cognitiveservices-speech datasets[audio]==2.18.0 jiwer librosa soundfile numpy
    python azure_asr_benchmark.py
"""

import subprocess
import sys
import os
import time
import csv
import io
import tempfile

import numpy as np
import soundfile as sf
import librosa
from datasets import load_dataset
from jiwer import wer, cer

import azure.cognitiveservices.speech as speechsdk

# ── Global config ────────────────────────────────────────────────────────────
N_SAMPLES        = 50
CSV_PATH         = '/workspace/azure_asr_benchmark_results.csv'
SAMPLES_CSV_PATH = '/workspace/azure_asr_benchmark_samples.csv'
ALFFA_TEST_DIR   = '/workspace/ALFFA_PUBLIC/ASR/AMHARIC/data/test'

AZURE_KEY    = os.environ.get('AZURE_SPEECH_KEY', '')
AZURE_REGION = os.environ.get('AZURE_SPEECH_REGION', '')

if not AZURE_KEY or not AZURE_REGION:
    print('ERROR: Set AZURE_SPEECH_KEY and AZURE_SPEECH_REGION environment variables.')
    sys.exit(1)

print(f'Azure region: {AZURE_REGION}')


# ═══════════════════════════════════════════════════════════════════════════════
# Clone ALFFA test data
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


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset configs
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


def _ensure_csv_header(path, fields):
    if not os.path.exists(path):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()


def append_to_csv(row_dict):
    _ensure_csv_header(CSV_PATH, CSV_FIELDS)
    with open(CSV_PATH, 'a', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row_dict)


def append_sample_to_csv(row_dict):
    _ensure_csv_header(SAMPLES_CSV_PATH, SAMPLES_CSV_FIELDS)
    with open(SAMPLES_CSV_PATH, 'a', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=SAMPLES_CSV_FIELDS).writerow(row_dict)


def _failed_row(ds_name, error_msg):
    return {
        'Dataset': ds_name, 'Model': 'Azure Speech (am-ET)', 'Type': 'api',
        'WER': '', 'CER': '', 'Avg Latency (sec)': '', 'Avg RTF': '',
        'N Samples': 0, 'Status': error_msg, 'REF': '', 'PRED': '',
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Audio helper
# ═══════════════════════════════════════════════════════════════════════════════

def get_audio_array(audio):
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
        arr = arr.mean(axis=1)
    if sr != TARGET_SR:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR
    return arr, sr


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset loaders (same as asr_test)
# ═══════════════════════════════════════════════════════════════════════════════

def _load_hf_samples(ds_cfg, n):
    hf_name       = ds_cfg['hf_name']
    hf_config     = ds_cfg.get('hf_config')
    splits_to_try = [ds_cfg['split'], 'train', 'validation']
    audio_fields  = ds_cfg['audio_fields']
    text_fields   = ds_cfg['text_fields']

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

    raw_samples = list(ds.take(n * 2))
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
        raise RuntimeError(f'No usable samples in {hf_name}')
    return samples


def _load_alffa_samples(n):
    text_file = os.path.join(ALFFA_TEST_DIR, 'text')
    if not os.path.isfile(text_file):
        raise FileNotFoundError(f'ALFFA text file not found at {text_file}')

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
        raise RuntimeError('ALFFA: no samples loaded.')
    return samples


def load_samples(ds_cfg, n=N_SAMPLES):
    if ds_cfg['loader'] == 'alffa':
        return _load_alffa_samples(n)
    return _load_hf_samples(ds_cfg, n)


# ═══════════════════════════════════════════════════════════════════════════════
# Azure ASR inference
# ═══════════════════════════════════════════════════════════════════════════════

def azure_transcribe(audio_array, sr=16_000):
    """Send audio to Azure Speech-to-Text and return the transcription."""
    # Save to temp WAV (Azure SDK reads from file)
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        tmp_path = tmp.name
        sf.write(tmp_path, audio_array, sr)

    try:
        speech_config = speechsdk.SpeechConfig(
            subscription=AZURE_KEY,
            region=AZURE_REGION,
        )
        speech_config.speech_recognition_language = 'am-ET'

        audio_config = speechsdk.audio.AudioConfig(filename=tmp_path)
        recognizer = speechsdk.SpeechRecognizer(
            speech_config=speech_config,
            audio_config=audio_config,
        )

        result = recognizer.recognize_once_async().get()

        if result.reason == speechsdk.ResultReason.RecognizedSpeech:
            return result.text.strip()
        elif result.reason == speechsdk.ResultReason.NoMatch:
            return ''
        else:
            cancellation = result.cancellation_details
            raise RuntimeError(
                f'Azure ASR failed: {result.reason} — {cancellation.reason}: '
                f'{cancellation.error_details}'
            )
    finally:
        os.unlink(tmp_path)


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate(samples):
    refs, preds, latencies, rtfs = [], [], [], []

    for i, sample in enumerate(samples):
        ref = sample['text']
        try:
            arr, audio_sr = get_audio_array(sample['audio'])
            duration = librosa.get_duration(y=arr, sr=16_000)

            t0 = time.perf_counter()
            pred = azure_transcribe(arr, 16_000)
            elapsed = time.perf_counter() - t0

            refs.append(ref)
            preds.append(pred)
            latencies.append(elapsed)
            rtfs.append(elapsed / duration if duration > 0 else 0.0)

            if (i + 1) % 10 == 0 or i == 0:
                print(f'      [{i+1}/{len(samples)}] Latency={elapsed:.3f}s')

        except Exception as sample_err:
            print(f'      [sample {i+1}/{len(samples)}] ERROR: {sample_err}')

    if not refs:
        raise RuntimeError('All samples failed — no predictions produced.')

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
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    clone_alffa()

    if os.path.exists(CSV_PATH):
        os.remove(CSV_PATH)
    if os.path.exists(SAMPLES_CSV_PATH):
        os.remove(SAMPLES_CSV_PATH)

    SEP  = '=' * 72
    SEP2 = '-' * 60
    MODEL_NAME = 'Azure Speech (am-ET)'

    print(f'\n{SEP}')
    print(f'Azure ASR Benchmark — Amharic (am-ET)')
    print(f'{SEP}\n')

    for idx_d, ds_cfg in enumerate(DATASETS, 1):
        ds_name = ds_cfg['name']
        print(f'\n  {SEP2}')
        print(f'  [{idx_d}/{len(DATASETS)}] Dataset: {ds_name}')
        print(f'  {SEP2}')

        try:
            print('    Loading samples...')
            samples = load_samples(ds_cfg, N_SAMPLES)
            print(f'    Loaded {len(samples)} samples.')

            print('    Running Azure ASR inference...')
            metrics = evaluate(samples)

            append_to_csv({
                'Dataset':           ds_name,
                'Model':             MODEL_NAME,
                'Type':              'api',
                'WER':               metrics['wer'],
                'CER':               metrics['cer'],
                'Avg Latency (sec)': metrics['avg_latency'],
                'Avg RTF':           metrics['avg_rtf'],
                'N Samples':         metrics['n_samples'],
                'Status':            'OK',
                'REF':               str(metrics['refs']),
                'PRED':              str(metrics['preds']),
            })

            for si in range(metrics['n_samples']):
                r = metrics['refs'][si]
                p = metrics['preds'][si]
                try:
                    sw = round(wer([r], [p]), 4)
                    sc = round(cer([r], [p]), 4)
                except Exception:
                    sw, sc = '', ''
                append_sample_to_csv({
                    'Dataset':       ds_name,
                    'Model':         MODEL_NAME,
                    'Type':          'api',
                    'Sample_Index':  si + 1,
                    'ref':           r,
                    'prediction':    p,
                    'Sample_WER':    sw,
                    'Sample_CER':    sc,
                    'Latency (sec)': round(metrics['latencies'][si], 4),
                    'RTF':           round(metrics['rtfs'][si], 4),
                })

            print(
                f"    WER={metrics['wer']:.4f}  CER={metrics['cer']:.4f}  "
                f"Latency={metrics['avg_latency']:.3f}s  RTF={metrics['avg_rtf']:.3f}  "
                f"N={metrics['n_samples']}  -> OK"
            )

        except Exception as e:
            err = f'FAILED: {type(e).__name__}: {e}'
            print(f'    {err}')
            append_to_csv(_failed_row(ds_name, err))

    print(f'\n{SEP}')
    print('Azure ASR Benchmark complete!')
    print(f'Results: {CSV_PATH}')
    print(f'Samples: {SAMPLES_CSV_PATH}')
    print(SEP)


if __name__ == '__main__':
    main()
