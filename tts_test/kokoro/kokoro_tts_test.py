#!/usr/bin/env python3
"""
Kokoro-82M Amharic TTS Benchmark

Tests whether Kokoro-82M (StyleTTS2 architecture) can produce Amharic speech
via its eSpeak-NG phonemizer using lang_code='am'.

Kokoro has no native Amharic training — this test probes whether eSpeak-NG's
Amharic IPA support is sufficient for intelligible output. Text is normalized
by amharic_tts_normalizer.py before being passed to Kokoro, ensuring all
numerals, currency, and agricultural units are converted to clean Amharic
words before eSpeak-NG processes them.

Evaluation metrics (identical to tts_test_automate.py for direct comparison):
  - MOS  via UTMOS predictor
  - WER / CER  via facebook/mms-1b-all ASR transcription of generated audio
  - Latency (seconds)
  - RTF (real-time factor)

Datasets (same 3 as tts_test_automate.py):
  - google/fleurs (am_et) — test split
  - ALFFA_PUBLIC/amharic — test set
  - shunyalabs/amharic-speech-dataset — train split (held-out portion)

Output:
  - kokoro_benchmark_results.csv   — aggregate metrics (one row per dataset)
  - kokoro_benchmark_samples.csv   — per-sample metrics

Usage:
    pip install kokoro>=0.9.2 soundfile transformers datasets[audio]==2.18.0 \\
                jiwer librosa torch torchaudio sentencepiece
    apt-get install -y espeak-ng
    python3 kokoro_tts_test.py
"""

import os
import sys
import csv
import gc
import time
import subprocess
import tempfile

import numpy as np
import torch
import soundfile as sf
import librosa
from datasets import load_dataset
from transformers import AutoProcessor, Wav2Vec2ForCTC
from jiwer import wer, cer

# ── Import the Amharic text normalizer ───────────────────────────────────────
# The normalizer resolves Arabic numerals, currency (ብር), agricultural units
# (ኩ/ሄ, t/ha), percentages, ranges, and dates to spoken Amharic before
# eSpeak-NG processes the text into IPA phonemes.
_NORMALIZER_PATHS = [
    '/workspace/amharic_tts_normalizer.py',          # Docker workspace
    os.path.join(os.path.dirname(__file__), '..', '..', 'amharic_tts_normalizer.py'),  # local dev
    os.path.join(os.path.expanduser('~'), 'Downloads', 'amharic_tts_normalizer.py'),
]

normalize_for_tts = None
for _path in _NORMALIZER_PATHS:
    _path = os.path.normpath(_path)
    if os.path.isfile(_path):
        import importlib.util
        _spec = importlib.util.spec_from_file_location('amharic_tts_normalizer', _path)
        _mod  = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        normalize_for_tts = _mod.normalize_for_tts
        print(f'Loaded amharic_tts_normalizer from: {_path}')
        break

if normalize_for_tts is None:
    print('WARNING: amharic_tts_normalizer.py not found — text will NOT be normalized.')
    print(f'Searched: {_NORMALIZER_PATHS}')
    normalize_for_tts = lambda t: t   # passthrough fallback


# ── Global config ─────────────────────────────────────────────────────────────
N_SAMPLES        = 50
CSV_PATH         = '/workspace/kokoro_benchmark_results.csv'
SAMPLES_CSV_PATH = '/workspace/kokoro_benchmark_samples.csv'
ALFFA_TEST_DIR   = '/workspace/ALFFA_PUBLIC/ASR/AMHARIC/data/test'
DEVICE           = 'cuda' if torch.cuda.is_available() else 'cpu'
KOKORO_LANG_CODE = 'am'       # Amharic — routed through eSpeak-NG
KOKORO_VOICE     = None       # None = Kokoro default voice for the language
KOKORO_SR        = 24000      # Kokoro output sample rate
EVAL_SR          = 16000      # UTMOS and MMS-1b-all expect 16 kHz

print(f'Device: {DEVICE}')
print(f'Kokoro lang_code: {KOKORO_LANG_CODE!r}')


# ═══════════════════════════════════════════════════════════════════════════════
# Step 1: Clone ALFFA test data (sparse checkout — identical to tts_test_automate)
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
# Dataset configs (identical to tts_test_automate.py)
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
        'skip':         30000,
    },
]


# ═══════════════════════════════════════════════════════════════════════════════
# CSV helpers
# ═══════════════════════════════════════════════════════════════════════════════

CSV_FIELDS = [
    'Dataset', 'Model', 'Type', 'Avg MOS', 'WER', 'CER',
    'Avg Latency (sec)', 'Avg RTF', 'N Samples', 'Status',
]

SAMPLES_CSV_FIELDS = [
    'Dataset', 'Model', 'Type', 'Sample_Index', 'Input_Text', 'Normalized_Text',
    'ASR_Transcription', 'Sample_MOS', 'Sample_WER', 'Sample_CER',
    'Latency (sec)', 'RTF', 'Audio_Duration',
]


def _ensure_csv(path, fields):
    if not os.path.exists(path):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()


def _append_csv(path, fields, row):
    _ensure_csv(path, fields)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=fields).writerow(row)


def _failed_row(ds_name, model_id, error_msg):
    return {
        'Dataset': ds_name, 'Model': model_id, 'Type': 'kokoro-styletts2',
        'Avg MOS': '', 'WER': '', 'CER': '',
        'Avg Latency (sec)': '', 'Avg RTF': '', 'N Samples': 0,
        'Status': error_msg,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset loaders (identical to tts_test_automate.py)
# ═══════════════════════════════════════════════════════════════════════════════

def _load_hf_samples(ds_cfg, n):
    hf_name       = ds_cfg['hf_name']
    hf_config     = ds_cfg.get('hf_config')
    splits_to_try = [ds_cfg['split'], 'train', 'validation']
    audio_fields  = ds_cfg['audio_fields']
    text_fields   = ds_cfg['text_fields']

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
            last_err = e

    if ds is None:
        raise RuntimeError(f'Could not load {hf_name}')

    skip_n = ds_cfg.get('skip', 0)
    if skip_n:
        ds = ds.skip(skip_n)
    raw = list(ds.take(n * 2))

    samples = []
    for row in raw:
        if len(samples) >= n:
            break
        text  = next((row.get(f) for f in text_fields  if row.get(f)),             None)
        audio = next((row.get(f) for f in audio_fields if row.get(f) is not None),  None)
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
        if len(samples) >= n:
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
# Evaluators: MMS-1b-all ASR + UTMOS MOS (identical to tts_test_automate.py)
# ═══════════════════════════════════════════════════════════════════════════════

def load_evaluators():
    print('Loading evaluators...')

    print('  Loading MMS-1b-all ASR (amh adapter)...')
    asr_proc  = AutoProcessor.from_pretrained('facebook/mms-1b-all')
    asr_model = Wav2Vec2ForCTC.from_pretrained('facebook/mms-1b-all')
    asr_proc.tokenizer.set_target_lang('amh')
    asr_model.load_adapter('amh')
    asr_model = asr_model.to(DEVICE).eval()
    print('  MMS-1b-all ASR ready.')

    print('  Loading UTMOS MOS predictor...')
    utmos = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True)
    utmos = utmos.to(DEVICE).eval()
    print('  UTMOS ready.')

    return {'asr_model': asr_model, 'asr_processor': asr_proc, 'utmos': utmos}


def transcribe(audio_16k: np.ndarray, evaluators: dict) -> str:
    """Run MMS-1b-all ASR on 16kHz mono audio, return Amharic text."""
    proc  = evaluators['asr_processor']
    model = evaluators['asr_model']
    inputs = proc(audio_16k, sampling_rate=EVAL_SR, return_tensors='pt').to(DEVICE)
    with torch.no_grad():
        logits = model(**inputs).logits
    ids = torch.argmax(logits, dim=-1)
    return proc.decode(ids[0])


def score_mos(audio_16k: np.ndarray, evaluators: dict) -> float:
    """Run UTMOS on 16kHz mono audio, return MOS float."""
    utmos = evaluators['utmos']
    wav_t = torch.tensor(audio_16k, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        score = utmos(wav_t, EVAL_SR)
    return float(score.item())


# ═══════════════════════════════════════════════════════════════════════════════
# Kokoro synthesis
# ═══════════════════════════════════════════════════════════════════════════════

def load_kokoro():
    """
    Load Kokoro KPipeline for Amharic via eSpeak-NG.

    Kokoro routes text through eSpeak-NG to produce IPA phonemes before
    synthesis. eSpeak-NG supports Amharic (lang code 'am'), so Kokoro
    may produce intelligible Amharic despite not being trained on it.

    Returns the pipeline, or raises ImportError / ValueError if unavailable.
    """
    try:
        from kokoro import KPipeline
    except ImportError:
        raise ImportError(
            'kokoro not installed. Run: pip install kokoro>=0.9.2\n'
            'Also install: apt-get install -y espeak-ng'
        )

    print(f'  Initialising Kokoro KPipeline(lang_code={KOKORO_LANG_CODE!r})...')
    try:
        pipeline = KPipeline(lang_code=KOKORO_LANG_CODE)
    except Exception as e:
        raise ValueError(
            f'Kokoro does not support lang_code={KOKORO_LANG_CODE!r}: {e}\n'
            'Amharic may not yet be in the Kokoro voice list. '
            'Check https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md'
        )

    print(f'  Kokoro pipeline ready (lang={KOKORO_LANG_CODE}, voice={KOKORO_VOICE}).')
    return pipeline


def synthesize_kokoro(pipeline, text: str) -> np.ndarray:
    """
    Synthesize Amharic text with Kokoro.

    Steps:
      1. Normalize raw text (numbers → Amharic words) via amharic_tts_normalizer
      2. Pass normalized text to Kokoro KPipeline
      3. Concatenate audio chunks (Kokoro splits long text into segments)
      4. Resample from 24kHz → 16kHz for evaluation

    Returns:
        np.ndarray: 16kHz mono float32 audio array
    """
    normalized = normalize_for_tts(text)

    chunks = []
    try:
        for _, _, audio_chunk in pipeline(normalized, voice=KOKORO_VOICE):
            if audio_chunk is not None and len(audio_chunk) > 0:
                chunks.append(np.array(audio_chunk, dtype=np.float32))
    except Exception as e:
        raise RuntimeError(f'Kokoro synthesis failed: {e}')

    if not chunks:
        raise RuntimeError('Kokoro returned empty audio')

    audio_24k = np.concatenate(chunks)

    # Resample 24kHz → 16kHz for UTMOS and MMS-1b-all
    audio_16k = librosa.resample(audio_24k, orig_sr=KOKORO_SR, target_sr=EVAL_SR)
    return audio_16k.astype(np.float32), normalized


# ═══════════════════════════════════════════════════════════════════════════════
# Benchmark loop
# ═══════════════════════════════════════════════════════════════════════════════

def run_benchmark(pipeline, evaluators):
    model_label = f'Kokoro-82M (lang={KOKORO_LANG_CODE})'

    for ds_cfg in DATASETS:
        ds_name = ds_cfg['name']
        print(f'\n── Dataset: {ds_name} ──')

        try:
            samples = load_samples(ds_cfg)
        except Exception as e:
            print(f'  ERROR loading dataset: {e}')
            _append_csv(CSV_PATH, CSV_FIELDS,
                        _failed_row(ds_name, model_label, f'Dataset load error: {e}'))
            continue

        mos_scores, wer_scores, cer_scores, latencies, rtfs = [], [], [], [], []

        for i, sample in enumerate(samples):
            raw_text = sample['text']

            # Reference audio duration (for RTF calculation)
            ref_audio = sample['audio']
            if isinstance(ref_audio, dict):
                ref_arr = np.array(ref_audio['array'], dtype=np.float32)
                ref_sr  = ref_audio.get('sampling_rate', EVAL_SR)
                if ref_arr.ndim > 1:
                    ref_arr = ref_arr.mean(axis=1)
                ref_duration = len(ref_arr) / ref_sr
            else:
                ref_duration = 1.0

            # ── Synthesize ────────────────────────────────────────────────────
            t_start = time.time()
            try:
                audio_16k, normalized_text = synthesize_kokoro(pipeline, raw_text)
            except Exception as e:
                print(f'  [{i+1}/{N_SAMPLES}] SYNTHESIS ERROR: {e}')
                _append_csv(SAMPLES_CSV_PATH, SAMPLES_CSV_FIELDS, {
                    'Dataset': ds_name, 'Model': model_label, 'Type': 'kokoro-styletts2',
                    'Sample_Index': i, 'Input_Text': raw_text, 'Normalized_Text': '',
                    'ASR_Transcription': '', 'Sample_MOS': '', 'Sample_WER': '',
                    'Sample_CER': '', 'Latency (sec)': '', 'RTF': '', 'Audio_Duration': '',
                })
                continue
            latency = time.time() - t_start
            audio_duration = len(audio_16k) / EVAL_SR
            rtf = latency / max(ref_duration, 1e-6)

            # ── Evaluate: MOS ─────────────────────────────────────────────────
            try:
                mos = score_mos(audio_16k, evaluators)
            except Exception as e:
                print(f'  [{i+1}] MOS error: {e}')
                mos = float('nan')

            # ── Evaluate: WER / CER ───────────────────────────────────────────
            try:
                asr_text = transcribe(audio_16k, evaluators)
                sample_wer = round(wer(raw_text, asr_text), 4)
                sample_cer = round(cer(raw_text, asr_text), 4)
            except Exception as e:
                print(f'  [{i+1}] ASR error: {e}')
                asr_text, sample_wer, sample_cer = '', float('nan'), float('nan')

            mos_scores.append(mos)
            wer_scores.append(sample_wer)
            cer_scores.append(sample_cer)
            latencies.append(latency)
            rtfs.append(rtf)

            print(
                f'  [{i+1:02d}/{N_SAMPLES}] '
                f'MOS={mos:.2f} WER={sample_wer:.3f} CER={sample_cer:.3f} '
                f'lat={latency:.2f}s RTF={rtf:.2f}'
            )

            _append_csv(SAMPLES_CSV_PATH, SAMPLES_CSV_FIELDS, {
                'Dataset':           ds_name,
                'Model':             model_label,
                'Type':              'kokoro-styletts2',
                'Sample_Index':      i,
                'Input_Text':        raw_text,
                'Normalized_Text':   normalized_text,
                'ASR_Transcription': asr_text,
                'Sample_MOS':        round(mos, 4),
                'Sample_WER':        sample_wer,
                'Sample_CER':        sample_cer,
                'Latency (sec)':     round(latency, 4),
                'RTF':               round(rtf, 4),
                'Audio_Duration':    round(audio_duration, 4),
            })

        # ── Aggregate row ─────────────────────────────────────────────────────
        def _safe_mean(lst):
            valid = [x for x in lst if not (isinstance(x, float) and np.isnan(x))]
            return round(sum(valid) / len(valid), 4) if valid else ''

        _append_csv(CSV_PATH, CSV_FIELDS, {
            'Dataset':           ds_name,
            'Model':             model_label,
            'Type':              'kokoro-styletts2',
            'Avg MOS':           _safe_mean(mos_scores),
            'WER':               _safe_mean(wer_scores),
            'CER':               _safe_mean(cer_scores),
            'Avg Latency (sec)': _safe_mean(latencies),
            'Avg RTF':           _safe_mean(rtfs),
            'N Samples':         len(mos_scores),
            'Status':            'ok',
        })

        print(f'  ✓ {ds_name}: MOS={_safe_mean(mos_scores)} '
              f'WER={_safe_mean(wer_scores)} CER={_safe_mean(cer_scores)}')


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print('=' * 70)
    print('Kokoro-82M Amharic TTS Benchmark')
    print(f'lang_code={KOKORO_LANG_CODE!r}  |  Evaluating {N_SAMPLES} samples per dataset')
    print('=' * 70)

    clone_alffa()

    # ── Load Kokoro ───────────────────────────────────────────────────────────
    print('\nLoading Kokoro...')
    try:
        pipeline = load_kokoro()
    except (ImportError, ValueError) as e:
        print(f'\nFATAL: {e}')
        print('\nKokoro could not be loaded for Amharic. Possible reasons:')
        print("  1. kokoro package not installed  →  pip install kokoro>=0.9.2")
        print("  2. espeak-ng not installed        →  apt-get install -y espeak-ng")
        print(f"  3. lang_code={KOKORO_LANG_CODE!r} not supported by Kokoro (check VOICES.md)")
        sys.exit(1)

    # ── Load evaluators ───────────────────────────────────────────────────────
    evaluators = load_evaluators()

    # ── Run benchmark ─────────────────────────────────────────────────────────
    run_benchmark(pipeline, evaluators)

    print('\n' + '=' * 70)
    print('Benchmark complete.')
    print(f'Results:  {CSV_PATH}')
    print(f'Samples:  {SAMPLES_CSV_PATH}')
    print('=' * 70)


if __name__ == '__main__':
    main()
