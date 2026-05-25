#!/usr/bin/env python3
"""
Amharic TTS Sequential Benchmark — 2 Models x 3 Datasets

Models evaluated:
  - AddisuSeteye/speecht5_tts_amharic   (SpeechT5 fine-tuned for Amharic)
  - AddisuSeteye/speecht5_tts_amharic2  (SpeechT5 fine-tuned for Amharic, v2)
  - facebook/mms-tts-amh                (VITS-based MMS TTS)
  # - Lwasinam/amharic-xtts-v2-spitchai-500h  (gated — needs HF token)

Datasets (text + reference audio):
  - google/fleurs (am_et)
  - ALFFA_PUBLIC/amharic (test set)
  - shunyalabs/amharic-speech-dataset

Evaluation metrics:
  - MOS  (UTMOS predictor)
  - WER / CER  (via MMS-1b-all ASR transcription of synthesized audio)
  - Latency (seconds)
  - RTF (real-time factor)

Each model is loaded once and evaluated against all datasets before
being unloaded (6 rows total).

Usage:
    pip install transformers datasets[audio]==2.18.0 jiwer librosa soundfile torch torchaudio sentencepiece TTS uroman epitran huggingface_hub
    python tts_test_automate.py
"""

import subprocess
import sys
import os
import time
import csv
import io
import gc
import tempfile

import importlib.util

import torch
import numpy as np
import soundfile as sf
import librosa
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    VitsModel,
    AutoProcessor,
    Wav2Vec2ForCTC,
    SpeechT5Processor,
    SpeechT5ForTextToSpeech,
    SpeechT5HifiGan,
)
from jiwer import wer, cer

# ── Global config ────────────────────────────────────────────────────────────
N_SAMPLES        = 50
CSV_PATH         = '/workspace/tts_benchmark_results.csv'
SAMPLES_CSV_PATH = '/workspace/tts_benchmark_samples.csv'
ALFFA_TEST_DIR   = '/workspace/ALFFA_PUBLIC/ASR/AMHARIC/data/test'
DEVICE           = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f'Device: {DEVICE}')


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
        'skip':         30000,  # first 30k used for F5-TTS training — skip to held-out split
    },
]

MODELS = [
    {'id': 'AddisuSeteye/speecht5_tts_amharic',  'type': 'speecht5'},
    {'id': 'AddisuSeteye/speecht5_tts_amharic2', 'type': 'speecht5'},
    {'id': 'facebook/mms-tts-amh',               'type': 'vits'},
    # {'id': 'Lwasinam/amharic-xtts-v2-spitchai-500h', 'type': 'xtts_amharic'},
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
        'Avg MOS':           '',
        'WER':               '',
        'CER':               '',
        'Avg Latency (sec)': '',
        'Avg RTF':           '',
        'N Samples':         0,
        'Status':            error_msg,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset loaders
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

    skip_n = ds_cfg.get('skip', 0)
    if skip_n:
        ds = ds.skip(skip_n)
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
        raise RuntimeError(
            f'No usable samples found in {hf_name} '
            f'(splits tried: {splits_to_try}, '
            f'audio fields: {audio_fields}, text fields: {text_fields}).'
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
            f'Found {len(transcripts)} transcripts and {len(wav_map)} WAV files.'
        )
    return samples


def load_samples(ds_cfg, n=N_SAMPLES):
    if ds_cfg['loader'] == 'alffa':
        return _load_alffa_samples(n)
    return _load_hf_samples(ds_cfg, n)


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluator loading (ASR + UTMOS — loaded once, kept in memory)
# ═══════════════════════════════════════════════════════════════════════════════

def load_evaluators():
    """Load MMS-1b-all ASR (with amh adapter) and UTMOS MOS predictor."""
    print('Loading evaluators...')

    # ── MMS-1b-all ASR with Amharic adapter ──
    print('  Loading MMS-1b-all ASR model with amh adapter...')
    asr_model_id = 'facebook/mms-1b-all'
    asr_processor = AutoProcessor.from_pretrained(asr_model_id)
    asr_model = Wav2Vec2ForCTC.from_pretrained(asr_model_id)
    asr_processor.tokenizer.set_target_lang('amh')
    asr_model.load_adapter('amh')
    asr_model = asr_model.to(DEVICE)
    asr_model.eval()
    print('  MMS-1b-all ASR ready.')

    # ── UTMOS MOS predictor ──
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


# ═══════════════════════════════════════════════════════════════════════════════
# TTS model builder
# ═══════════════════════════════════════════════════════════════════════════════

def build_tts_model(model_cfg):
    """Load a TTS model and return a dict with objects needed for synthesis."""
    model_type = model_cfg['type']
    model_id   = model_cfg['id']

    if model_type == 'speecht5':
        # Use base SpeechT5 processor (fine-tuned repos often lack preprocessor_config.json)
        processor = SpeechT5Processor.from_pretrained('microsoft/speecht5_tts')
        model = SpeechT5ForTextToSpeech.from_pretrained(model_id).to(DEVICE)
        model.eval()

        # Load HiFi-GAN vocoder for waveform synthesis
        vocoder = SpeechT5HifiGan.from_pretrained('microsoft/speecht5_hifigan').to(DEVICE)
        vocoder.eval()

        # Load x-vector speaker embeddings
        xvector_ds = load_dataset('Matthijs/cmu-arctic-xvectors', split='validation')
        speaker_embedding = torch.tensor(xvector_ds[7306]['xvector']).unsqueeze(0).to(DEVICE)

        return {
            'model': model,
            'processor': processor,
            'vocoder': vocoder,
            'speaker_embedding': speaker_embedding,
            'type': model_type,
        }

    elif model_type == 'xtts_amharic':
        import epitran
        from huggingface_hub import snapshot_download
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts

        # Download the fine-tuned Amharic XTTS-v2 model
        print(f'  Downloading {model_id} from HuggingFace Hub...')
        model_dir = snapshot_download(model_id)
        print(f'  Model downloaded to: {model_dir}')

        # Load the normalizer module from the repo
        normalizer_path = os.path.join(model_dir, 'amharic_financial_normalizer.py')
        spec = importlib.util.spec_from_file_location('normalizer', normalizer_path)
        normalizer_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(normalizer_module)

        # Initialize epitran for Amharic transliteration
        epi = epitran.Epitran('amh-Ethi-pp')

        # Load XTTS model manually
        config = XttsConfig()
        config.load_json(os.path.join(model_dir, 'config.json'))
        config.model_args.dvae_checkpoint = os.path.join(model_dir, 'dvae.pth')
        config.model_args.mel_norm_file = os.path.join(model_dir, 'mel_stats.pth')
        config.model_args.vocab_file = os.path.join(model_dir, 'vocab.json')

        model = Xtts.init_from_config(config)
        model.load_checkpoint(
            config,
            checkpoint_path=os.path.join(model_dir, 'checkpoint_232000.pth'),
            vocab_path=os.path.join(model_dir, 'vocab.json'),
            use_deepspeed=False,
        )
        model.cuda()

        return {
            'model': model,
            'epi': epi,
            'normalizer': normalizer_module,
            'type': model_type,
        }

    elif model_type == 'vits':
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = VitsModel.from_pretrained(model_id).to(DEVICE)
        model.eval()
        return {'model': model, 'tokenizer': tokenizer, 'type': model_type}

    else:
        raise ValueError(f'Unknown TTS model type: {model_type}')


# ═══════════════════════════════════════════════════════════════════════════════
# Synthesis
# ═══════════════════════════════════════════════════════════════════════════════

def synthesize(tts_obj, text, ref_audio_path=None):
    """
    Synthesize speech from text using the loaded TTS model.
    Returns (audio_np, sample_rate).
    """
    model_type = tts_obj['type']

    if model_type == 'speecht5':
        model     = tts_obj['model']
        processor = tts_obj['processor']
        vocoder   = tts_obj['vocoder']
        spk_emb   = tts_obj['speaker_embedding']

        inputs = processor(text=text, return_tensors='pt').to(DEVICE)
        with torch.no_grad():
            speech = model.generate_speech(inputs['input_ids'], spk_emb, vocoder=vocoder)
        audio_np = speech.cpu().numpy()
        sr = 16000
        return audio_np, sr

    elif model_type == 'xtts_amharic':
        model      = tts_obj['model']
        epi        = tts_obj['epi']
        normalizer = tts_obj['normalizer']

        # Preprocess: normalize Amharic financial text, then transliterate
        text = normalizer.normalize_amharic_financial_text(text)
        text = epi.transliterate(text)

        # Get speaker conditioning from reference audio
        gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
            audio_path=[ref_audio_path],
        )

        out = model.inference(
            text=text,
            language='am',
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
            temperature=0.5,
            length_penalty=1.0,
            repetition_penalty=2.0,
            top_k=50,
            top_p=0.8,
            enable_text_splitting=True,
        )
        audio_np = np.array(out['wav'], dtype=np.float32)
        sr = 24000
        return audio_np, sr

    elif model_type == 'vits':
        tokenizer = tts_obj['tokenizer']
        model     = tts_obj['model']
        inputs = tokenizer(text, return_tensors='pt').to(DEVICE)
        with torch.no_grad():
            output = model(**inputs)
        audio_np = output.waveform.squeeze().cpu().numpy()
        sr = model.config.sampling_rate
        return audio_np, sr

    else:
        raise ValueError(f'Unknown TTS type: {model_type}')


# ═══════════════════════════════════════════════════════════════════════════════
# MOS & ASR evaluation helpers
# ═══════════════════════════════════════════════════════════════════════════════

def compute_mos(utmos_model, audio_np, sr):
    """Compute UTMOS quality score. Resamples to 16kHz if needed."""
    if sr != 16000:
        audio_np = librosa.resample(audio_np, orig_sr=sr, target_sr=16000)
    wav_tensor = torch.from_numpy(audio_np).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        score = utmos_model(wav_tensor, sr=16000)
    return round(float(score.item()), 4)


def transcribe_for_eval(asr_model, asr_processor, audio_np, sr):
    """Transcribe synthesized audio using MMS-1b-all ASR. Returns text."""
    if sr != 16000:
        audio_np = librosa.resample(audio_np, orig_sr=sr, target_sr=16000)
    inputs = asr_processor(
        audio_np, sampling_rate=16000, return_tensors='pt'
    ).to(DEVICE)
    with torch.no_grad():
        logits = asr_model(**inputs).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = asr_processor.batch_decode(predicted_ids)[0]
    return transcription.strip()


# ═══════════════════════════════════════════════════════════════════════════════
# Reference audio helper (for XTTS-v2 voice cloning)
# ═══════════════════════════════════════════════════════════════════════════════

def save_reference_audio(samples):
    """Save the first sample's audio as a temporary WAV file for XTTS speaker reference."""
    audio = samples[0]['audio']
    if isinstance(audio, dict):
        arr = audio.get('array')
        sr  = audio.get('sampling_rate', 16000)
        if arr is None:
            raw = audio.get('bytes') or audio.get('path')
            arr, sr = sf.read(io.BytesIO(raw) if isinstance(raw, (bytes, bytearray)) else raw)
    elif isinstance(audio, (bytes, bytearray)):
        arr, sr = sf.read(io.BytesIO(audio))
    else:
        raise ValueError(f'Cannot extract reference audio: {type(audio)}')

    arr = np.array(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)

    tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False, dir='/workspace')
    sf.write(tmp.name, arr, sr)
    tmp.close()
    return tmp.name


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate(tts_obj, samples, evaluators, model_cfg, ref_audio_path=None):
    """Run TTS on each sample, then evaluate with ASR and UTMOS."""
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
            audio_np, sr = synthesize(tts_obj, text, ref_audio_path)
            elapsed = time.perf_counter() - t0

            duration = len(audio_np) / sr if sr > 0 else 0.0

            # MOS
            sample_mos = compute_mos(utmos_model, audio_np, sr)

            # ASR transcription of synthesized audio
            asr_text = transcribe_for_eval(asr_model, asr_processor, audio_np, sr)

            # WER / CER against original text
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
                'Sample_Index':     i + 1,
                'Input_Text':       text,
                'ASR_Transcription': asr_text,
                'Sample_MOS':       sample_mos,
                'Sample_WER':       sample_wer,
                'Sample_CER':       sample_cer,
                'Latency (sec)':    round(elapsed, 4),
                'RTF':              round(rtf, 4),
                'Audio_Duration':   round(duration, 4),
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
        raise RuntimeError(
            f'All {len(samples)} samples failed — no results produced.'
        )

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

    # Load evaluators once (ASR + UTMOS)
    evaluators = load_evaluators()

    total_models   = len(MODELS)
    total_datasets = len(DATASETS)

    for idx_m, model_cfg in enumerate(MODELS, 1):
        model_id   = model_cfg['id']
        model_type = model_cfg['type']

        print(f'\n{SEP}')
        print(f'[{idx_m}/{total_models}] MODEL: {model_id}  ({model_type})')
        print(SEP)

        tts_obj          = None
        model_load_error = None

        try:
            print('  Loading TTS model...')
            tts_obj = build_tts_model(model_cfg)
            print('  TTS model ready.')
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

                    # For XTTS Amharic, save a reference audio from the dataset
                    ref_audio_path = None
                    if model_type == 'xtts_amharic':
                        ref_audio_path = save_reference_audio(samples)
                        print(f'    Reference audio saved: {ref_audio_path}')

                    print('    Running TTS + evaluation...')
                    metrics = evaluate(
                        tts_obj, samples, evaluators, model_cfg, ref_audio_path
                    )

                    append_to_csv({
                        'Dataset':           ds_name,
                        'Model':             model_id,
                        'Type':              model_type,
                        'Avg MOS':           metrics['avg_mos'],
                        'WER':               metrics['wer'],
                        'CER':               metrics['cer'],
                        'Avg Latency (sec)': metrics['avg_latency'],
                        'Avg RTF':           metrics['avg_rtf'],
                        'N Samples':         metrics['n_samples'],
                        'Status':            'OK',
                    })

                    # Write per-sample rows
                    for sr_row in metrics['sample_rows']:
                        sr_row['Dataset'] = ds_name
                        sr_row['Model']   = model_id
                        sr_row['Type']    = model_type
                        append_sample_to_csv(sr_row)

                    print(
                        f"    MOS={metrics['avg_mos']:.2f}  "
                        f"WER={metrics['wer']:.4f}  CER={metrics['cer']:.4f}  "
                        f"Latency={metrics['avg_latency']:.3f}s  "
                        f"RTF={metrics['avg_rtf']:.3f}  "
                        f"N={metrics['n_samples']}  -> OK"
                    )

                    # Clean up reference audio
                    if ref_audio_path and os.path.exists(ref_audio_path):
                        os.remove(ref_audio_path)

                except Exception as e:
                    err = f'FAILED: {type(e).__name__}: {e}'
                    print(f'    {err}')
                    append_to_csv(_failed_row(ds_name, model_id, model_type, err))
                    print('    Failure recorded in CSV.')

        finally:
            # Release TTS model memory
            if tts_obj is not None:
                for key in list(tts_obj.keys()):
                    if key != 'type':
                        try:
                            del tts_obj[key]
                        except Exception:
                            pass
                del tts_obj
                tts_obj = None
            gc.collect()
            torch.cuda.empty_cache()
            print(f'\n  [{idx_m}/{total_models}] TTS model GPU memory released.')

    # Release evaluators
    del evaluators
    gc.collect()
    torch.cuda.empty_cache()

    print(f'\n{SEP}')
    print('TTS Benchmark complete!')
    print(f'Results saved to: {os.path.abspath(CSV_PATH)}')
    print(f'Samples saved to: {os.path.abspath(SAMPLES_CSV_PATH)}')
    print(SEP)


if __name__ == '__main__':
    main()
