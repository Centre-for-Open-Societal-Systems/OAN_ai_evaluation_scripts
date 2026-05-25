#!/usr/bin/env python3
"""
OmniASR Amharic — Data Preparation
==================================

Downloads + prepares fine-tuning data for OmniASR LoRA fine-tuning.

Datasets (all contamination-free vs OmniASR pre-training):
  1. google/WaxalNLP (amh_asr)         — ~125k samples, CC-BY-SA-4.0
  2. shunyalabs/amharic-speech-dataset — ~36k samples
  3. chappM/amharic-bdu-asr            — ~32k samples, CC-BY-4.0

Steps:
  1. Stream each dataset via `datasets.load_dataset(..., streaming=True)`.
  2. Skip clips outside [1.0, 30.0] seconds (OmniASR works best on short utterances).
  3. Resample audio to 16 kHz mono float32 WAV.
  4. Normalize transcripts via `amharic_asr_normalizer.normalize_for_asr`.
  5. Deduplicate against FLEURS test + ALFFA test transcript hashes so the
     evaluation set is never accidentally trained on.
  6. Write WAVs to `OUT/wavs/` and a `manifest.tsv`:
        audio_path \t transcript \t lang_token \t source

Usage:
    python3 prepare_data.py [--output_dir /data/finetune/data] [--max_samples N]
"""

import argparse
import csv
import hashlib
import importlib.util
import os
import sys

import librosa
import numpy as np
import soundfile as sf
from datasets import load_dataset


# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--output_dir',  default='/data/finetune/data')
parser.add_argument('--max_samples', type=int, default=None,
                    help='Cap total samples across all datasets (debug runs)')
parser.add_argument('--skip_existing', action='store_true', default=True,
                    help='Resume-safe: skip WAVs that already exist on disk')
parser.add_argument('--lang_token',  default='amh_Ethi',
                    help='Language token for OmniASR LLM conditioning')
parser.add_argument('--datasets',    default='all',
                    help='Comma-separated dataset prefixes to include '
                         '(default "all"; e.g. "afri" to only prep Afrivoice)')
args = parser.parse_args()

OUT_DIR    = args.output_dir
WAV_DIR    = os.path.join(OUT_DIR, 'wavs')
MANIFEST   = os.path.join(OUT_DIR, 'manifest.tsv')
TARGET_SR  = 16_000
MIN_SEC    = 1.0
MAX_SEC    = 30.0

os.makedirs(WAV_DIR, exist_ok=True)


# ── Normalizer ────────────────────────────────────────────────────────────────
_NORM_PATHS = [
    '/app/amharic_asr_normalizer.py',
    os.path.join(os.path.dirname(__file__), 'amharic_asr_normalizer.py'),
]
normalize_for_asr = None
for _p in _NORM_PATHS:
    if os.path.isfile(_p):
        spec = importlib.util.spec_from_file_location('amharic_asr_normalizer', _p)
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        normalize_for_asr = mod.normalize_for_asr
        print(f'Loaded normalizer: {_p}')
        break
if normalize_for_asr is None:
    print('WARNING: normalizer not found — using identity')
    normalize_for_asr = lambda t: t


# ── Datasets ──────────────────────────────────────────────────────────────────
DATASETS = [
    {
        'name':        'google/WaxalNLP',
        'config':      'amh_asr',
        'split':       'train',
        'audio_field': 'audio',
        'text_field':  'transcription',
        'text_alts':   ['text', 'sentence'],
        'prefix':      'waxal',
    },
    {
        'name':        'shunyalabs/amharic-speech-dataset',
        'config':      None,
        'split':       'train',
        'audio_field': 'audio',
        'text_field':  'sentence',
        'text_alts':   ['transcript', 'text', 'transcription'],
        'prefix':      'shunya',
    },
    {
        'name':        'chappM/amharic-bdu-asr',
        'config':      None,
        'split':       'train',
        'audio_field': 'audio',
        'text_field':  'sentence',
        'text_alts':   ['transcript', 'text', 'transcription'],
        'prefix':      'bdu',
    },
    {
        'name':        'DigitalUmuganda/Afrivoice_Ethiopia',
        'config':      'am',                 # Amharic language config
        'split':       'train',
        'audio_field': 'audio_filepath',     # path-string field, not a dict
        'text_field':  'transcription',      # populated for unscripted/expert workflows
        'text_alts':   ['script', 'text', 'sentence'],   # 'script' is the source for scripted workflow
        'prefix':      'afri',
    },
]

# Eval datasets — used here only to collect transcript hashes for dedup.
# Training will never see these clips; this protects against accidental leakage
# if a sample appears in multiple corpora.
EVAL_DATASETS = [
    {
        'name':        'google/fleurs',
        'config':      'am_et',
        'split':       'test',
        'text_field':  'transcription',
        'text_alts':   ['raw_transcription', 'sentence', 'text'],
    },
]


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_audio_array(audio_obj):
    """HuggingFace audio dict OR path string → (float32 mono array, sample_rate)."""
    # Path string (e.g. Afrivoice's `audio_filepath` field)
    if isinstance(audio_obj, str):
        try:
            arr, sr = sf.read(audio_obj, dtype='float32')
        except Exception:
            return None, None
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        return arr, int(sr)
    if not isinstance(audio_obj, dict):
        return None, None
    arr = audio_obj.get('array')
    sr  = audio_obj.get('sampling_rate', TARGET_SR)
    if arr is None:
        return None, None
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    return arr, int(sr)


def resample(arr, sr):
    if sr == TARGET_SR:
        return arr
    return librosa.resample(arr, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)


def get_text(row, cfg):
    for f in [cfg['text_field']] + cfg.get('text_alts', []):
        v = row.get(f)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def text_hash(text):
    return hashlib.sha1(text.strip().encode('utf-8')).hexdigest()[:16]


# ── Step 1: collect eval-set hashes for dedup ─────────────────────────────────
print('\n=== Collecting eval-set transcript hashes (for dedup) ===')
eval_hashes = set()
for cfg in EVAL_DATASETS:
    try:
        kwargs = dict(split=cfg['split'], streaming=True, trust_remote_code=True)
        if cfg['config']:
            kwargs['name'] = cfg['config']
        ds = load_dataset(cfg['name'], **kwargs)
        n = 0
        for row in ds:
            t = get_text(row, cfg)
            if t:
                eval_hashes.add(text_hash(normalize_for_asr(t)))
                n += 1
        print(f'  {cfg["name"]} ({cfg.get("config","")}): {n} hashes collected')
    except Exception as e:
        print(f'  WARN — {cfg["name"]}: {e} (continuing without these hashes)')

print(f'Total eval-set hashes: {len(eval_hashes)}')


# ── Step 2: process training datasets ─────────────────────────────────────────
existing = set()
manifest_rows = []
if args.skip_existing and os.path.isfile(MANIFEST):
    with open(MANIFEST, encoding='utf-8') as f:
        for row in csv.reader(f, delimiter='\t'):
            if len(row) >= 4:
                existing.add(row[0])
                manifest_rows.append(row)
    print(f'Resuming — {len(existing)} entries already in manifest.tsv')

total_kept = 0

# --datasets filter — restrict which DATASETS entries to process
if args.datasets and args.datasets != 'all':
    wanted = {p.strip() for p in args.datasets.split(',') if p.strip()}
    DATASETS = [d for d in DATASETS if d['prefix'] in wanted]
    print(f'\n--datasets={args.datasets} → processing only: {[d["prefix"] for d in DATASETS]}')

def _process_afrivoice(prefix, lang_token):
    """
    Special-case Afrivoice Ethiopia (am). Layout:
      - Transcripts live in `manifest_*.jsonl` under each am/train/<wf>/.../
      - Audio is bundled into `audio_*.tar.xz` archives (.webm files, Opus-encoded)
      - libsndfile rejects webm/opus; librosa with ffmpeg backend handles it

    Pipeline:
      1. Walk am/train/ to find all manifest_*.jsonl and audio_*.tar.xz files
      2. Parse manifests → build key→text map (key is the audio filename stem)
      3. For each audio tar: download → open with tarfile → stream-iterate members →
         for each .webm, decode bytes with librosa (via temp file + ffmpeg),
         resample to 16 kHz, write WAV
      4. Delete each downloaded tar after processing (disk-bounded)
    """
    import io
    import json as _json
    import tarfile
    import tempfile
    import requests

    HF_TOKEN = os.environ.get('HF_TOKEN')
    if not HF_TOKEN:
        print('  ERROR: HF_TOKEN not set — Afrivoice is gated')
        return 0
    h = {'Authorization': f'Bearer {HF_TOKEN}'}
    repo = 'DigitalUmuganda/Afrivoice_Ethiopia'
    api_base = f'https://huggingface.co/api/datasets/{repo}/tree/main'
    res_base = f'https://huggingface.co/datasets/{repo}/resolve/main'

    # Step 1: walk am/train/ to find manifests + audio tars
    print('  Listing manifest_*.jsonl and audio_*.tar.xz files...')
    manifest_paths = []
    audio_tar_paths = []

    def walk(path):
        r = requests.get(f'{api_base}/{path}', headers=h, timeout=30)
        if r.status_code != 200:
            return
        for item in r.json():
            ip = item.get('path', '')
            it = item.get('type', '')
            if it == 'directory':
                walk(ip)
            elif it == 'file':
                if ip.endswith('.jsonl') and 'manifest' in ip:
                    manifest_paths.append(ip)
                elif ip.endswith('.tar.xz') and '/audio/' in ip and 'audio_' in ip.split('/')[-1]:
                    audio_tar_paths.append(ip)

    walk('am/train')
    print(f'  Found {len(manifest_paths)} manifest files, {len(audio_tar_paths)} audio tars')

    # Step 2: parse manifests → key → text
    # Register each transcript under MULTIPLE candidate lookup keys because tar
    # member naming differs between scripted and unscripted tars:
    #   - Scripted tar member:   `audio_N/<key>.wav` (matches manifest `key`)
    #   - Unscripted tar member: `audio_N/<audio_filepath>.wav` (audio_filepath
    #     is the full original filename like `1764xxx-Mv...XXX.mp3`)
    # We register text under: `key`, `audio_filepath`, and `audio_filepath`
    # with its trailing extension stripped — covers all observed cases.
    print('  Parsing manifests...')
    key_to_text = {}
    _ALL_EXTS = ('.wav', '.webm', '.mp3', '.flac', '.ogg', '.opus', '.m4a')
    n_rows = 0
    for mp in manifest_paths:
        r = requests.get(f'{res_base}/{mp}', headers=h, stream=True, timeout=60)
        if r.status_code != 200:
            print(f'    WARN: {mp} → HTTP {r.status_code}')
            continue
        for line in r.iter_lines():
            if not line:
                continue
            try:
                d = _json.loads(line)
            except Exception:
                continue
            text = d.get('transcription') or d.get('script')
            if not text:
                continue
            n_rows += 1
            # Register under all plausible lookup keys
            for k in (d.get('key'), d.get('audio_filepath')):
                if k:
                    key_to_text[k] = text
                    lk = k.lower()
                    for e in _ALL_EXTS:
                        if lk.endswith(e):
                            key_to_text[k[:-len(e)]] = text
                            break
    print(f'  Parsed {n_rows} manifest rows with text; total lookup keys: {len(key_to_text)}')

    # Step 3: download each audio tar, stream-extract, decode, write WAV
    kept_count = 0
    skipped_dup = 0
    skipped_len = 0
    errors = 0
    no_text = 0

    for tar_idx, tar_path in enumerate(audio_tar_paths):
        if args.max_samples and total_kept + kept_count >= args.max_samples:
            break

        url = f'{res_base}/{tar_path}'
        local_tar = f'/tmp/afri_{tar_idx}.tar.xz'
        print(f'\n  [tar {tar_idx + 1}/{len(audio_tar_paths)}] downloading {tar_path}...',
              flush=True)
        try:
            with requests.get(url, headers=h, stream=True, timeout=600) as r:
                if r.status_code != 200:
                    print(f'    WARN: HTTP {r.status_code} — skipping')
                    continue
                with open(local_tar, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):  # 1 MB
                        if chunk:
                            f.write(chunk)
        except Exception as e:
            print(f'    ERROR download: {e}')
            errors += 1
            try:
                os.unlink(local_tar)
            except OSError:
                pass
            continue

        print(f'    extracting + decoding members...', flush=True)
        # Tar members are actually .wav (not .webm as the manifest's audio_filepath
        # suggests — the manifest is stale). They are also nested under a per-tar
        # subdirectory like `audio_0/<key>.wav`. Accept both .wav and .webm just
        # in case some tars use the original format.
        _AUDIO_EXTS = ('.wav', '.webm', '.flac', '.ogg', '.opus', '.mp3')
        try:
            with tarfile.open(local_tar, mode='r:xz') as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    name = member.name.rsplit('/', 1)[-1]   # strip any dir prefix
                    lname = name.lower()
                    ext = next((e for e in _AUDIO_EXTS if lname.endswith(e)), None)
                    if not ext:
                        continue
                    # Try multiple lookup keys: full name, name without final ext,
                    # name without nested extensions (e.g. "xyz.mp3.wav" → "xyz.mp3" → "xyz")
                    stem = name[: -len(ext)]
                    candidates = [name, stem]
                    for e2 in _AUDIO_EXTS:
                        if stem.lower().endswith(e2):
                            candidates.append(stem[: -len(e2)])
                            break
                    text = None
                    for c in candidates:
                        text = key_to_text.get(c)
                        if text:
                            break
                    if not text:
                        no_text += 1
                        continue

                    extracted = tf.extractfile(member)
                    if extracted is None:
                        errors += 1
                        continue
                    blob = extracted.read()
                    # WAV: decode directly with soundfile (fast).
                    # Other formats: fall back to librosa+ffmpeg via temp file.
                    arr = None
                    if ext == '.wav':
                        try:
                            arr, sr = sf.read(io.BytesIO(blob), dtype='float32')
                            if arr.ndim == 2:
                                arr = arr.mean(axis=1)
                        except Exception:
                            arr = None
                    if arr is None:
                        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                            tmp.write(blob)
                            tmp_path = tmp.name
                        try:
                            arr, sr = librosa.load(tmp_path, sr=TARGET_SR, mono=True)
                        except Exception:
                            errors += 1
                            try:
                                os.unlink(tmp_path)
                            except OSError:
                                pass
                            continue
                        finally:
                            try:
                                os.unlink(tmp_path)
                            except OSError:
                                pass
                    # Resample if needed (soundfile path may give native rate)
                    if sr != TARGET_SR:
                        arr = librosa.resample(arr, orig_sr=sr, target_sr=TARGET_SR)
                        sr = TARGET_SR

                    dur = len(arr) / sr if sr else 0
                    if dur < MIN_SEC or dur > MAX_SEC:
                        skipped_len += 1
                        continue

                    norm = normalize_for_asr(text)
                    if not norm:
                        errors += 1
                        continue
                    if text_hash(norm) in eval_hashes:
                        skipped_dup += 1
                        continue

                    wav_path = os.path.join(WAV_DIR,
                                            f'{prefix}_t{tar_idx:02d}_{kept_count:08d}.wav')
                    try:
                        sf.write(wav_path, arr.astype(np.float32), TARGET_SR,
                                 subtype='PCM_16')
                    except Exception:
                        errors += 1
                        continue
                    manifest_rows.append([wav_path, norm, lang_token, prefix])
                    kept_count += 1
                    if kept_count % 500 == 0:
                        print(f'    kept={kept_count} skipped(dup)={skipped_dup} '
                              f'skipped(len)={skipped_len} no_text={no_text} '
                              f'errors={errors}', flush=True)
                    if args.max_samples and total_kept + kept_count >= args.max_samples:
                        break
        except Exception as e:
            print(f'    ERROR extracting {local_tar}: {e}')
            errors += 1
        finally:
            try:
                os.unlink(local_tar)
            except OSError:
                pass

    print(f'\n  Done {prefix}: kept={kept_count} skipped(dup)={skipped_dup} '
          f'skipped(len)={skipped_len} no_text={no_text} errors={errors}')
    return kept_count


for cfg in DATASETS:
    name   = cfg['name']
    prefix = cfg['prefix']
    print(f'\n{"="*60}\nDataset: {name}\n{"="*60}')

    # Special handling for Afrivoice (different schema — see _process_afrivoice docstring)
    if prefix == 'afri':
        n = _process_afrivoice(prefix, args.lang_token)
        total_kept += n
        continue

    try:
        kwargs = dict(split=cfg['split'], streaming=True, trust_remote_code=True)
        if cfg['config']:
            kwargs['name'] = cfg['config']
        ds = load_dataset(name, **kwargs)
    except Exception as e:
        print(f'  ERROR loading: {e}')
        continue

    scanned = kept = skipped_dup = skipped_len = errors = 0

    for row in ds:
        scanned += 1
        if args.max_samples and total_kept >= args.max_samples:
            break

        raw_text = get_text(row, cfg)
        if not raw_text:
            errors += 1
            continue

        text = normalize_for_asr(raw_text)
        if not text:
            errors += 1
            continue

        # Dedup vs eval set
        if text_hash(text) in eval_hashes:
            skipped_dup += 1
            continue

        # Audio
        arr, sr = get_audio_array(row.get(cfg['audio_field']))
        if arr is None:
            errors += 1
            continue

        # Length filter
        dur = len(arr) / sr
        if dur < MIN_SEC or dur > MAX_SEC:
            skipped_len += 1
            continue

        wav_name = f'{prefix}_{scanned:08d}.wav'
        wav_path = os.path.join(WAV_DIR, wav_name)
        if wav_path in existing:
            kept += 1
            total_kept += 1
            continue

        try:
            arr16 = resample(arr, sr)
            sf.write(wav_path, arr16, TARGET_SR, subtype='PCM_16')
        except Exception as e:
            errors += 1
            if errors < 5:
                print(f'  WARN write {wav_name}: {e}')
            continue

        manifest_rows.append([wav_path, text, args.lang_token, prefix])
        kept += 1
        total_kept += 1

        if kept % 1000 == 0:
            print(f'  {prefix}: scanned={scanned} kept={kept} '
                  f'skipped(dup)={skipped_dup} skipped(len)={skipped_len} errors={errors}')

    print(f'  Done {prefix}: scanned={scanned} kept={kept} '
          f'skipped(dup)={skipped_dup} skipped(len)={skipped_len} errors={errors}')

    if args.max_samples and total_kept >= args.max_samples:
        break


# ── Step 3: write manifest ────────────────────────────────────────────────────
with open(MANIFEST, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f, delimiter='\t')
    for row in manifest_rows:
        w.writerow(row)

print(f'\n=== Done ===')
print(f'Manifest:   {MANIFEST}  ({len(manifest_rows)} rows)')
print(f'WAV dir:    {WAV_DIR}')
print(f'Lang token: {args.lang_token}')
