#!/usr/bin/env python3
"""
F5-TTS Amharic Benchmark

Evaluates the fine-tuned F5-TTS Amharic model across 3 datasets.
Checkpoint and vocab are mounted at /f5tts_ckpt inside the container.

Datasets:
  - google/fleurs (am_et)
  - ALFFA_PUBLIC/amharic (test set)
  - shunyalabs/amharic-speech-dataset  (skip first 30k — held out from training)

Metrics:
  - MOS  (UTMOS predictor)
  - WER / CER  (via MMS-1b-all ASR transcription of synthesized audio)
  - Latency (seconds)
  - RTF (real-time factor)

F5-TTS requires a reference audio + reference transcript per dataset.
The first sample from each dataset is used as the speaker reference;
the remaining N_SAMPLES are evaluated.
"""

import subprocess
import sys
import os
import time
import csv
import io
import gc
import tempfile

import torch
import numpy as np
import soundfile as sf
import librosa
from datasets import load_dataset
from transformers import AutoProcessor, Wav2Vec2ForCTC
from jiwer import wer, cer

# ── Config ───────────────────────────────────────────────────────────────────
N_SAMPLES        = 50
CSV_PATH         = '/workspace/tts_benchmark_results.csv'
SAMPLES_CSV_PATH = '/workspace/tts_benchmark_samples.csv'
ALFFA_TEST_DIR   = '/workspace/ALFFA_PUBLIC/ASR/AMHARIC/data/test'
CKPT_FILE        = '/f5tts_ckpt/model_last.pt'
VOCAB_FILE       = '/f5tts_ckpt/vocab.txt'
DEVICE           = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f'Device: {DEVICE}')
print(f'Checkpoint: {CKPT_FILE}')
print(f'Vocab:      {VOCAB_FILE}')


# ═══════════════════════════════════════════════════════════════════════════════
# ALFFA clone
# ═══════════════════════════════════════════════════════════════════════════════

def clone_alffa():
    if os.path.isdir(ALFFA_TEST_DIR):
        print('ALFFA_PUBLIC already present — skipping clone.')
        return
    print('Cloning ALFFA_PUBLIC...')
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
# Datasets
# ═══════════════════════════════════════════════════════════════════════════════

DATASETS = [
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
    {
        'name':         'shunyalabs/amharic-speech-dataset',
        'loader':       'hf',
        'hf_name':      'shunyalabs/amharic-speech-dataset',
        'hf_config':    None,
        'split':        'train',
        'audio_fields': ['audio'],
        'text_fields':  ['sentence', 'transcript', 'text'],
        'skip':         30000,  # first 30k used for training — evaluate on held-out split
    },
]


def _load_hf_samples(ds_cfg, n):
    hf_name       = ds_cfg['hf_name']
    hf_config     = ds_cfg.get('hf_config')
    splits_to_try = [ds_cfg['split'], 'train', 'validation']
    audio_fields  = ds_cfg['audio_fields']
    text_fields   = ds_cfg['text_fields']
    skip_n        = ds_cfg.get('skip', 0)

    ds = None
    for split in splits_to_try:
        if ds is not None:
            break
        try:
            kwargs = dict(split=split, streaming=True, trust_remote_code=True)
            if hf_config:
                kwargs['name'] = hf_config
            ds = load_dataset(hf_name, **kwargs)
        except Exception as e:
            pass

    if ds is None:
        raise RuntimeError(f'Could not load {hf_name}')

    if skip_n:
        ds = ds.skip(skip_n)

    # Take extra to account for missing fields
    raw_samples = list(ds.take((n + 1) * 2))

    samples = []
    for row in raw_samples:
        if len(samples) >= n + 1:  # +1 for reference
            break
        text  = next((row.get(f) for f in text_fields  if row.get(f)), None)
        audio = next((row.get(f) for f in audio_fields if row.get(f) is not None), None)
        if text is None or audio is None:
            continue
        samples.append({'audio': audio, 'text': text})

    if not samples:
        raise RuntimeError(f'No usable samples found in {hf_name}')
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
        if len(samples) >= n + 1:
            break
        wav_path = wav_map.get(utt_id)
        if wav_path is None:
            continue
        try:
            arr, sr = sf.read(wav_path)
            samples.append({'audio': {'array': arr, 'sampling_rate': sr}, 'text': transcript})
        except Exception:
            continue

    if not samples:
        raise RuntimeError('ALFFA: no samples loaded')
    return samples


def load_samples(ds_cfg, n=N_SAMPLES):
    if ds_cfg['loader'] == 'alffa':
        return _load_alffa_samples(n)
    return _load_hf_samples(ds_cfg, n)


# ═══════════════════════════════════════════════════════════════════════════════
# Audio helpers
# ═══════════════════════════════════════════════════════════════════════════════

def get_audio_array(audio, target_sr=16000):
    if isinstance(audio, dict):
        arr = audio.get('array')
        sr  = audio.get('sampling_rate', target_sr)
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
    if sr != target_sr:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr)
    return arr, target_sr


def save_reference_audio(sample):
    """Save a sample's audio to a temp WAV file. Returns (path, text)."""
    arr, sr = get_audio_array(sample['audio'], target_sr=16000)
    tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False, dir='/workspace')
    sf.write(tmp.name, arr, sr)
    tmp.close()
    return tmp.name, sample['text']


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluators (loaded once, kept in memory)
# ═══════════════════════════════════════════════════════════════════════════════

def load_evaluators():
    print('Loading evaluators...')

    print('  Loading MMS-1b-all ASR (amh adapter)...')
    asr_model_id  = 'facebook/mms-1b-all'
    asr_processor = AutoProcessor.from_pretrained(asr_model_id)
    asr_model     = Wav2Vec2ForCTC.from_pretrained(asr_model_id)
    asr_processor.tokenizer.set_target_lang('amh')
    asr_model.load_adapter('amh')
    asr_model = asr_model.to(DEVICE)
    asr_model.eval()
    print('  MMS ASR ready.')

    print('  Loading UTMOS MOS predictor...')
    utmos = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True)
    utmos = utmos.to(DEVICE)
    utmos.eval()
    print('  UTMOS ready.')

    return {'asr_model': asr_model, 'asr_processor': asr_processor, 'utmos': utmos}


# ═══════════════════════════════════════════════════════════════════════════════
# F5-TTS model
# ═══════════════════════════════════════════════════════════════════════════════

def load_f5tts():
    # utils_infer.py is patched at Docker build time (patch_f5tts.py) to use
    # _load_state_dict_flexible(), which copies trained rows and pads extras
    # when the checkpoint vocab size doesn't match the current vocab.txt.
    from f5_tts.api import F5TTS
    print(f'  Loading F5-TTS from {CKPT_FILE}...')
    model = F5TTS(
        model='F5TTS_v1_Base',
        ckpt_file=CKPT_FILE,
        vocab_file=VOCAB_FILE,
    )
    print('  F5-TTS ready.')
    return model


def synthesize(model, text, ref_audio_path, ref_text):
    audio_np, sr, _ = model.infer(
        ref_file=ref_audio_path,
        ref_text=ref_text,
        gen_text=text,
        nfe_step=32,
        speed=1.0,
    )
    return np.array(audio_np, dtype=np.float32), sr


# ═══════════════════════════════════════════════════════════════════════════════
# MOS + ASR scoring helpers
# ═══════════════════════════════════════════════════════════════════════════════

def compute_mos(utmos_model, audio_np, sr):
    if sr != 16000:
        audio_np = librosa.resample(audio_np, orig_sr=sr, target_sr=16000)
    wav_tensor = torch.from_numpy(audio_np).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        score = utmos_model(wav_tensor, sr=16000)
    return round(float(score.item()), 4)


def transcribe(asr_model, asr_processor, audio_np, sr):
    if sr != 16000:
        audio_np = librosa.resample(audio_np, orig_sr=sr, target_sr=16000)
    inputs = asr_processor(audio_np, sampling_rate=16000, return_tensors='pt').to(DEVICE)
    with torch.no_grad():
        logits = asr_model(**inputs).logits
    ids = torch.argmax(logits, dim=-1)
    return asr_processor.batch_decode(ids)[0].strip()


# ═══════════════════════════════════════════════════════════════════════════════
# CSV helpers
# ═══════════════════════════════════════════════════════════════════════════════

CSV_FIELDS = ['Dataset', 'Model', 'Type', 'Avg MOS', 'WER', 'CER',
              'Avg Latency (sec)', 'Avg RTF', 'N Samples', 'Status']

SAMPLES_CSV_FIELDS = ['Dataset', 'Model', 'Type', 'Sample_Index', 'Input_Text',
                      'ASR_Transcription', 'Sample_MOS', 'Sample_WER', 'Sample_CER',
                      'Latency (sec)', 'RTF', 'Audio_Duration']


def _ensure_header(path, fields):
    if not os.path.exists(path):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()


def append_row(path, fields, row):
    _ensure_header(path, fields)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=fields).writerow(row)


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation loop
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_dataset(f5model, samples, ref_audio_path, ref_text, evaluators, ds_name):
    asr_model     = evaluators['asr_model']
    asr_processor = evaluators['asr_processor']
    utmos_model   = evaluators['utmos']

    mos_scores, wer_scores, cer_scores, latencies, rtfs = [], [], [], [], []

    for i, sample in enumerate(samples):
        text = sample['text']
        try:
            t0 = time.perf_counter()
            audio_np, sr = synthesize(f5model, text, ref_audio_path, ref_text)
            elapsed = time.perf_counter() - t0

            duration = len(audio_np) / sr if sr > 0 else 0.0

            sample_mos = compute_mos(utmos_model, audio_np, sr)
            asr_text   = transcribe(asr_model, asr_processor, audio_np, sr)

            try:
                sample_wer = round(wer([text], [asr_text]), 4)
                sample_cer = round(cer([text], [asr_text]), 4)
            except Exception:
                sample_wer, sample_cer = 1.0, 1.0

            rtf = elapsed / duration if duration > 0 else 0.0

            mos_scores.append(sample_mos)
            wer_scores.append(sample_wer)
            cer_scores.append(sample_cer)
            latencies.append(elapsed)
            rtfs.append(rtf)

            append_row(SAMPLES_CSV_PATH, SAMPLES_CSV_FIELDS, {
                'Dataset':           ds_name,
                'Model':             CKPT_FILE,
                'Type':              'f5tts',
                'Sample_Index':      i + 1,
                'Input_Text':        text,
                'ASR_Transcription': asr_text,
                'Sample_MOS':        sample_mos,
                'Sample_WER':        sample_wer,
                'Sample_CER':        sample_cer,
                'Latency (sec)':     round(elapsed, 4),
                'RTF':               round(rtf, 4),
                'Audio_Duration':    round(duration, 4),
            })

            if (i + 1) % 10 == 0 or i == 0:
                print(f'    [{i+1}/{len(samples)}] MOS={sample_mos:.2f}  '
                      f'WER={sample_wer:.4f}  Latency={elapsed:.3f}s  RTF={rtf:.3f}')

        except Exception as e:
            print(f'    [sample {i+1}] ERROR: {e}')

    if not mos_scores:
        raise RuntimeError('All samples failed')

    return {
        'avg_mos':     round(sum(mos_scores) / len(mos_scores), 4),
        'wer':         round(sum(wer_scores) / len(wer_scores), 4),
        'cer':         round(sum(cer_scores) / len(cer_scores), 4),
        'avg_latency': round(sum(latencies)  / len(latencies),  4),
        'avg_rtf':     round(sum(rtfs)       / len(rtfs),       4),
        'n_samples':   len(mos_scores),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    clone_alffa()

    # Remove old results
    for p in [CSV_PATH, SAMPLES_CSV_PATH]:
        if os.path.exists(p):
            os.remove(p)

    evaluators = load_evaluators()
    f5model    = load_f5tts()

    SEP  = '=' * 72
    SEP2 = '-' * 60

    for ds_cfg in DATASETS:
        ds_name = ds_cfg['name']
        print(f'\n{SEP}')
        print(f'Dataset: {ds_name}')
        print(SEP)

        try:
            print('  Loading samples...')
            # Load N+1 samples: first is speaker reference, rest are evaluated
            all_samples = load_samples(ds_cfg, n=N_SAMPLES + 1)

            ref_audio_path, ref_text = save_reference_audio(all_samples[0])
            eval_samples = all_samples[1:N_SAMPLES + 1]
            print(f'  Reference: "{ref_text[:60]}..."')
            print(f'  Evaluating {len(eval_samples)} samples...')

            metrics = evaluate_dataset(f5model, eval_samples, ref_audio_path, ref_text,
                                       evaluators, ds_name)

            append_row(CSV_PATH, CSV_FIELDS, {
                'Dataset':           ds_name,
                'Model':             CKPT_FILE,
                'Type':              'f5tts',
                'Avg MOS':           metrics['avg_mos'],
                'WER':               metrics['wer'],
                'CER':               metrics['cer'],
                'Avg Latency (sec)': metrics['avg_latency'],
                'Avg RTF':           metrics['avg_rtf'],
                'N Samples':         metrics['n_samples'],
                'Status':            'OK',
            })

            print(f'\n  MOS={metrics["avg_mos"]:.2f}  WER={metrics["wer"]:.4f}  '
                  f'CER={metrics["cer"]:.4f}  Latency={metrics["avg_latency"]:.3f}s  '
                  f'RTF={metrics["avg_rtf"]:.3f}  N={metrics["n_samples"]}  -> OK')

            if os.path.exists(ref_audio_path):
                os.remove(ref_audio_path)

        except Exception as e:
            print(f'  FAILED: {type(e).__name__}: {e}')
            append_row(CSV_PATH, CSV_FIELDS, {
                'Dataset': ds_name, 'Model': CKPT_FILE, 'Type': 'f5tts',
                'Avg MOS': '', 'WER': '', 'CER': '', 'Avg Latency (sec)': '',
                'Avg RTF': '', 'N Samples': 0, 'Status': f'FAILED: {e}',
            })

    del evaluators
    del f5model
    gc.collect()
    torch.cuda.empty_cache()

    print(f'\n{SEP}')
    print('Benchmark complete!')
    print(f'Results: {CSV_PATH}')
    print(f'Samples: {SAMPLES_CSV_PATH}')
    print(SEP)


if __name__ == '__main__':
    main()
