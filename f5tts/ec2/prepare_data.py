#!/usr/bin/env python3
"""
F5-TTS Amharic Data Preparation
=================================
Downloads and prepares training data for F5-TTS Amharic fine-tuning.

Sources (all contamination-free):
  1. shunyalabs/amharic-speech-dataset  — 36k samples
  2. chappM/amharic-bdu-asr             — 32k samples, CC-BY 4.0
  3. google/WaxalNLP (amh_asr)          — 125k samples, image-description speech, CC-BY 4.0

Steps:
  1. Load each dataset from HuggingFace (streaming, uses HF_HOME cache)
  2. Normalize transcripts via amharic_tts_normalizer.py
  3. Resample audio to 16kHz mono WAV
  4. Write WAV files to OUTPUT_DIR/wavs/
  5. Write metadata.csv: audio_file|text  (F5-TTS pipe-delimited format)
  6. Build vocab.txt from all unique characters in the transcripts

Usage:
    python3 prepare_data.py [--output_dir /data/models/f5tts_data] [--max_samples N]

Output:
    /data/models/f5tts_data/
        wavs/           ← 16kHz mono WAV files
        metadata.csv    ← audio_file|text (absolute paths)
        vocab.txt       ← one character per line
"""

import os
import sys
import csv
import argparse
import importlib.util
import numpy as np
import soundfile as sf
import librosa
from datasets import load_dataset

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--output_dir',  default='/data/models/f5tts_data')
parser.add_argument('--max_samples', type=int, default=None,
                    help='Cap total samples (for quick test runs)')
parser.add_argument('--skip_existing', action='store_true', default=True,
                    help='Skip WAV files that already exist (resume-safe)')
args = parser.parse_args()

OUTPUT_DIR = args.output_dir
WAV_DIR    = os.path.join(OUTPUT_DIR, 'wavs')
META_CSV   = os.path.join(OUTPUT_DIR, 'metadata.csv')
VOCAB_FILE = os.path.join(OUTPUT_DIR, 'vocab.txt')
TARGET_SR  = 16000

os.makedirs(WAV_DIR, exist_ok=True)

# ── Load normalizer ───────────────────────────────────────────────────────────
_NORMALIZER_PATHS = [
    '/app/amharic_tts_normalizer.py',
    os.path.join(os.path.dirname(__file__), '..', '..', 'amharic_tts_normalizer.py'),
    os.path.join(os.path.expanduser('~'), 'Downloads', 'amharic_tts_normalizer.py'),
]

normalize_for_tts = None
for _p in _NORMALIZER_PATHS:
    _p = os.path.normpath(_p)
    if os.path.isfile(_p):
        spec = importlib.util.spec_from_file_location('amharic_tts_normalizer', _p)
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        normalize_for_tts = mod.normalize_for_tts
        print(f'Loaded normalizer: {_p}')
        break

if normalize_for_tts is None:
    print('WARNING: normalizer not found — transcripts will not be normalized')
    normalize_for_tts = lambda t: t


# ── Dataset configs ───────────────────────────────────────────────────────────
DATASETS = [
    {
        'name':         'shunyalabs/amharic-speech-dataset',
        'split':        'train',
        'config':       None,
        'audio_field':  'audio',
        'text_field':   'transcript',
        'text_alts':    ['sentence', 'text'],
        'prefix':       'shunya',
    },
    {
        'name':         'chappM/amharic-bdu-asr',
        'split':        'train',
        'config':       None,
        'audio_field':  'audio',
        'text_field':   'sentence',
        'text_alts':    ['transcript', 'text'],
        'prefix':       'bdu',
    },
    {
        'name':         'google/WaxalNLP',
        'split':        'train',
        'config':       'amh_asr',
        'audio_field':  'audio',
        'text_field':   'transcription',
        'text_alts':    ['text', 'sentence'],
        'prefix':       'waxal',
        'ethiopic_only': True,   # reject samples with non-Ethiopic chars (emojis, Latin, Korean)
        'max_text_len':  200,    # skip very long image descriptions
    },
]


# ── Helpers ───────────────────────────────────────────────────────────────────

import re as _re
_ETHIOPIC_OK = _re.compile(
    r'^[\u1200-\u139F'           # Ethiopic block
    r'\u2D80-\u2DDF'             # Ethiopic Extended
    r'\uAB01-\uAB2F'             # Ethiopic Extended-A
    r'\s\d'                      # whitespace and digits (normalizer converts digits)
    r'!\"#%&\'()*+,\-./:;<=>?'   # basic punctuation
    r'።፤፥፦፧፨'                   # Amharic-specific punctuation
    r']+$'
)

def load_audio(audio_obj) -> tuple[np.ndarray, int]:
    """Extract (array, sample_rate) from a HuggingFace audio dict."""
    if isinstance(audio_obj, dict):
        arr = np.array(audio_obj['array'], dtype=np.float32)
        sr  = int(audio_obj.get('sampling_rate', TARGET_SR))
    else:
        raise ValueError(f'Unknown audio type: {type(audio_obj)}')

    # Stereo → mono
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    return arr, sr


def resample_to_16k(arr: np.ndarray, sr: int) -> np.ndarray:
    if sr == TARGET_SR:
        return arr
    return librosa.resample(arr, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)


def get_text(row: dict, cfg: dict) -> str | None:
    for field in [cfg['text_field']] + cfg['text_alts']:
        val = row.get(field)
        if val and isinstance(val, str) and val.strip():
            return val.strip()
    return None


# ── Main preparation loop ─────────────────────────────────────────────────────

all_rows  = []   # (wav_path, normalized_text)
all_chars = set()
total     = 0

# Check for existing metadata to support resuming
existing_files = set()
if args.skip_existing and os.path.isfile(META_CSV):
    with open(META_CSV, encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='|')
        for row in reader:
            if len(row) >= 2:
                existing_files.add(row[0])
                all_rows.append((row[0], row[1]))
                all_chars.update(row[1])
    print(f'Resuming — {len(existing_files)} existing entries found in metadata.csv')

# Fast-path: if metadata.csv already has the full dataset, skip all streaming
_wav_count = len(list(os.scandir(WAV_DIR))) if os.path.isdir(WAV_DIR) else 0
if len(existing_files) >= 190000 and _wav_count >= len(existing_files):
    print(f'Dataset already complete ({len(existing_files)} samples, {_wav_count} WAVs). Skipping streaming.')
    # Re-read all chars from existing metadata for vocab
    all_chars = set(c for _, t in all_rows for c in t)
    # Jump straight to writing vocab and exiting
    DATASETS_TO_PROCESS = []
else:
    DATASETS_TO_PROCESS = DATASETS

for ds_cfg in DATASETS_TO_PROCESS:
    ds_name = ds_cfg['name']
    prefix  = ds_cfg['prefix']
    print(f'\n{"="*60}')
    print(f'Dataset: {ds_name}')
    print(f'{"="*60}')

    try:
        kwargs = dict(split=ds_cfg['split'], streaming=True, trust_remote_code=True)
        if ds_cfg['config']:
            kwargs['name'] = ds_cfg['config']
        ds = load_dataset(ds_name, **kwargs)
    except Exception as e:
        print(f'ERROR loading {ds_name}: {e}')
        continue

    scanned = kept = skipped = errors = 0

    for row in ds:
        scanned += 1

        if args.max_samples and total >= args.max_samples:
            print(f'Reached max_samples={args.max_samples} — stopping.')
            break

        # Get text
        raw_text = get_text(row, ds_cfg)
        if not raw_text:
            errors += 1
            continue

        # Ethiopic-only filter (used for WaxalNLP to reject emojis/Latin/Korean)
        if ds_cfg.get('ethiopic_only') and not _ETHIOPIC_OK.match(raw_text.strip()):
            errors += 1
            continue

        # Max text length filter
        if ds_cfg.get('max_text_len') and len(raw_text) > ds_cfg['max_text_len']:
            errors += 1
            continue

        # Normalize transcript
        try:
            norm_text = normalize_for_tts(raw_text)
        except Exception:
            norm_text = raw_text

        if not norm_text.strip():
            errors += 1
            continue

        # Determine output WAV filename
        wav_name = f'{prefix}_{scanned:06d}.wav'
        wav_path = os.path.join(WAV_DIR, wav_name)

        # Skip if already written (resume support)
        if args.skip_existing and wav_path in existing_files:
            skipped += 1
            continue

        # Load and resample audio
        try:
            audio_obj = row.get(ds_cfg['audio_field'])
            if audio_obj is None:
                errors += 1
                continue
            arr, sr = load_audio(audio_obj)
            arr_16k = resample_to_16k(arr, sr)
        except Exception as e:
            errors += 1
            continue

        # Skip very short clips (< 0.5s) — F5-TTS struggles with them
        if len(arr_16k) < TARGET_SR * 0.5:
            errors += 1
            continue

        # Skip very long clips (> 30s) — memory issues during training
        if len(arr_16k) > TARGET_SR * 30:
            errors += 1
            continue

        # Write WAV
        try:
            sf.write(wav_path, arr_16k, TARGET_SR)
        except Exception as e:
            print(f'  WAV write error at {wav_path}: {e}')
            errors += 1
            continue

        all_rows.append((wav_path, norm_text))
        all_chars.update(norm_text)
        existing_files.add(wav_path)
        kept += 1
        total += 1

        if scanned % 1000 == 0:
            print(f'  {scanned:6d} scanned — {kept:5d} kept — {skipped:5d} skipped — {errors:4d} errors')

    print(f'  Done: {scanned} scanned, {kept} kept, {skipped} skipped, {errors} errors')

# ── Write metadata.csv ────────────────────────────────────────────────────────
print(f'\nWriting metadata.csv ({len(all_rows)} rows) → {META_CSV}')
with open(META_CSV, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f, delimiter='|')
    for wav_path, text in all_rows:
        writer.writerow([wav_path, text])

# ── Write vocab.txt ───────────────────────────────────────────────────────────
# F5-TTS vocab: one character per line, sorted
vocab = sorted(all_chars)
print(f'Writing vocab.txt ({len(vocab)} characters) → {VOCAB_FILE}')
with open(VOCAB_FILE, 'w', encoding='utf-8') as f:
    for ch in vocab:
        f.write(ch + '\n')

print(f'\n{"="*60}')
print(f'Data preparation complete.')
print(f'  Total samples : {len(all_rows)}')
print(f'  WAV directory : {WAV_DIR}')
print(f'  Metadata CSV  : {META_CSV}')
print(f'  Vocab file    : {VOCAB_FILE}')
print(f'  Vocab size    : {len(vocab)} characters')
print(f'{"="*60}')
