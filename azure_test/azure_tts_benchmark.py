#!/usr/bin/env python3
"""
Azure Speech Services — Amharic TTS Benchmark

Tests Azure's paid TTS voices for Amharic (am-ET):
  - am-ET-MekdesNeural (female)
  - am-ET-AmehaNeural  (male)

Uses the same 3 datasets and metrics as the open-source TTS benchmark.

Requires:
    AZURE_SPEECH_KEY    — Azure Speech Services API key
    AZURE_SPEECH_REGION — Azure region (e.g., eastus)

Usage:
    pip install azure-cognitiveservices-speech datasets[audio]==2.18.0 jiwer librosa soundfile torch torchaudio transformers
    python azure_tts_benchmark.py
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

import azure.cognitiveservices.speech as speechsdk

# ── Global config ────────────────────────────────────────────────────────────
N_SAMPLES        = 50
CSV_PATH         = '/workspace/azure_tts_benchmark_results.csv'
SAMPLES_CSV_PATH = '/workspace/azure_tts_benchmark_samples.csv'
ALFFA_TEST_DIR   = '/workspace/ALFFA_PUBLIC/ASR/AMHARIC/data/test'
DEVICE           = 'cuda' if torch.cuda.is_available() else 'cpu'

AZURE_KEY    = os.environ.get('AZURE_SPEECH_KEY', '')
AZURE_REGION = os.environ.get('AZURE_SPEECH_REGION', '')

if not AZURE_KEY or not AZURE_REGION:
    print('ERROR: Set AZURE_SPEECH_KEY and AZURE_SPEECH_REGION environment variables.')
    sys.exit(1)

print(f'Device: {DEVICE}')
print(f'Azure region: {AZURE_REGION}')

VOICES = [
    {'name': 'am-ET-MekdesNeural', 'gender': 'female'},
    {'name': 'am-ET-AmehaNeural',  'gender': 'male'},
]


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
    'Dataset', 'Model', 'Type', 'Sample_Index', 'Input_Text',
    'ASR_Transcription', 'Sample_MOS', 'Sample_WER', 'Sample_CER',
    'Latency (sec)', 'RTF', 'Audio_Duration',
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


def _failed_row(ds_name, voice_name, error_msg):
    return {
        'Dataset': ds_name, 'Model': f'Azure TTS ({voice_name})', 'Type': 'api',
        'Avg MOS': '', 'WER': '', 'CER': '', 'Avg Latency (sec)': '',
        'Avg RTF': '', 'N Samples': 0, 'Status': error_msg,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset loaders (same as tts_test)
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
# Evaluators (ASR + UTMOS — loaded once)
# ═══════════════════════════════════════════════════════════════════════════════

def load_evaluators():
    print('Loading evaluators...')

    print('  Loading MMS-1b-all ASR model with amh adapter...')
    asr_model_id = 'facebook/mms-1b-all'
    asr_processor = AutoProcessor.from_pretrained(asr_model_id)
    asr_model = Wav2Vec2ForCTC.from_pretrained(asr_model_id)
    asr_processor.tokenizer.set_target_lang('amh')
    asr_model.load_adapter('amh')
    asr_model = asr_model.to(DEVICE)
    asr_model.eval()
    print('  MMS-1b-all ASR ready.')

    print('  Loading UTMOS MOS predictor...')
    utmos = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True)
    utmos = utmos.to(DEVICE)
    utmos.eval()
    print('  UTMOS ready.')

    return {
        'asr_model': asr_model,
        'asr_processor': asr_processor,
        'utmos': utmos,
    }


def compute_mos(utmos_model, audio_np, sr):
    if sr != 16000:
        audio_np = librosa.resample(audio_np, orig_sr=sr, target_sr=16000)
    wav_tensor = torch.from_numpy(audio_np).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        score = utmos_model(wav_tensor, sr=16000)
    return round(float(score.item()), 4)


def transcribe_for_eval(asr_model, asr_processor, audio_np, sr):
    if sr != 16000:
        audio_np = librosa.resample(audio_np, orig_sr=sr, target_sr=16000)
    inputs = asr_processor(audio_np, sampling_rate=16000, return_tensors='pt').to(DEVICE)
    with torch.no_grad():
        logits = asr_model(**inputs).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = asr_processor.batch_decode(predicted_ids)[0]
    return transcription.strip()


# ═══════════════════════════════════════════════════════════════════════════════
# Azure TTS synthesis
# ═══════════════════════════════════════════════════════════════════════════════

def azure_synthesize(text, voice_name):
    """Send text to Azure TTS, return (audio_np, sample_rate)."""
    speech_config = speechsdk.SpeechConfig(
        subscription=AZURE_KEY,
        region=AZURE_REGION,
    )
    speech_config.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm
    )

    ssml = (
        f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="am-ET">'
        f'<voice name="{voice_name}">{text}</voice>'
        f'</speak>'
    )

    synthesizer = speechsdk.SpeechSynthesizer(
        speech_config=speech_config,
        audio_config=None,  # return audio data in memory
    )

    result = synthesizer.speak_ssml_async(ssml).get()

    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        audio_data = result.audio_data
        # Parse WAV bytes — skip 44-byte header
        audio_np = np.frombuffer(audio_data[44:], dtype=np.int16).astype(np.float32) / 32768.0
        return audio_np, 16000
    else:
        cancellation = result.cancellation_details
        raise RuntimeError(
            f'Azure TTS failed: {result.reason} — {cancellation.reason}: '
            f'{cancellation.error_details}'
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate(voice_name, samples, evaluators):
    asr_model     = evaluators['asr_model']
    asr_processor = evaluators['asr_processor']
    utmos_model   = evaluators['utmos']

    mos_scores, wer_scores, cer_scores = [], [], []
    latencies, rtfs = [], []
    sample_rows = []

    for i, sample in enumerate(samples):
        text = sample['text']
        try:
            t0 = time.perf_counter()
            audio_np, sr = azure_synthesize(text, voice_name)
            elapsed = time.perf_counter() - t0

            duration = len(audio_np) / sr if sr > 0 else 0.0

            sample_mos = compute_mos(utmos_model, audio_np, sr)
            asr_text = transcribe_for_eval(asr_model, asr_processor, audio_np, sr)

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

            sample_rows.append({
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
                print(
                    f'      [{i+1}/{len(samples)}] '
                    f'MOS={sample_mos:.2f}  WER={sample_wer:.4f}  '
                    f'Latency={elapsed:.3f}s  RTF={rtf:.3f}'
                )

        except Exception as sample_err:
            print(f'      [sample {i+1}/{len(samples)}] ERROR: {sample_err}')

    if not mos_scores:
        raise RuntimeError('All samples failed — no results produced.')

    return {
        'avg_mos':     round(sum(mos_scores) / len(mos_scores), 4),
        'wer':         round(sum(wer_scores) / len(wer_scores), 4),
        'cer':         round(sum(cer_scores) / len(cer_scores), 4),
        'avg_latency': round(sum(latencies) / len(latencies), 4),
        'avg_rtf':     round(sum(rtfs) / len(rtfs), 4),
        'n_samples':   len(mos_scores),
        'sample_rows': sample_rows,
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

    evaluators = load_evaluators()

    for voice_cfg in VOICES:
        voice_name = voice_cfg['name']
        model_label = f'Azure TTS ({voice_name})'

        print(f'\n{SEP}')
        print(f'Voice: {voice_name} ({voice_cfg["gender"]})')
        print(f'{SEP}')

        for idx_d, ds_cfg in enumerate(DATASETS, 1):
            ds_name = ds_cfg['name']
            print(f'\n  {SEP2}')
            print(f'  [{idx_d}/{len(DATASETS)}] Dataset: {ds_name}')
            print(f'  {SEP2}')

            try:
                print('    Loading samples...')
                samples = load_samples(ds_cfg, N_SAMPLES)
                print(f'    Loaded {len(samples)} samples.')

                print('    Running Azure TTS + evaluation...')
                metrics = evaluate(voice_name, samples, evaluators)

                append_to_csv({
                    'Dataset':           ds_name,
                    'Model':             model_label,
                    'Type':              'api',
                    'Avg MOS':           metrics['avg_mos'],
                    'WER':               metrics['wer'],
                    'CER':               metrics['cer'],
                    'Avg Latency (sec)': metrics['avg_latency'],
                    'Avg RTF':           metrics['avg_rtf'],
                    'N Samples':         metrics['n_samples'],
                    'Status':            'OK',
                })

                for sr_row in metrics['sample_rows']:
                    sr_row['Dataset'] = ds_name
                    sr_row['Model']   = model_label
                    sr_row['Type']    = 'api'
                    append_sample_to_csv(sr_row)

                print(
                    f"    MOS={metrics['avg_mos']:.2f}  "
                    f"WER={metrics['wer']:.4f}  CER={metrics['cer']:.4f}  "
                    f"Latency={metrics['avg_latency']:.3f}s  "
                    f"RTF={metrics['avg_rtf']:.3f}  "
                    f"N={metrics['n_samples']}  -> OK"
                )

            except Exception as e:
                err = f'FAILED: {type(e).__name__}: {e}'
                print(f'    {err}')
                append_to_csv(_failed_row(ds_name, voice_name, err))

    del evaluators
    gc.collect()
    torch.cuda.empty_cache()

    print(f'\n{SEP}')
    print('Azure TTS Benchmark complete!')
    print(f'Results: {CSV_PATH}')
    print(f'Samples: {SAMPLES_CSV_PATH}')
    print(SEP)


if __name__ == '__main__':
    main()
