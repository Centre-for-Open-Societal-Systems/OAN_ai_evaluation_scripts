#!/usr/bin/env python3
"""
F5-TTS Amharic Training Orchestrator
======================================
Trains F5-TTS for TOTAL_EPOCHS, pausing every EVAL_INTERVAL epochs to:
  1. Save a named checkpoint  (epoch_5/, epoch_10/, ...)
  2. Evaluate the checkpoint using UTMOS (MOS), MMS-1b-all (WER/CER),
     latency, and RTF — same metrics as f5tts_benchmark.py
  3. Log per-epoch loss to loss_log.csv

Training uses F5-TTS's finetune_cli.py (correct entry point for custom data).
Evaluators are loaded ONLY during evaluation windows — not during training —
so GPU memory is fully available to the trainer.

All outputs land in /data/models/finetune/:
  loss_log.csv          — epoch, step, loss (one row per logged step)
  eval_results.csv      — epoch, dataset, MOS, WER, CER, latency, RTF
  eval_samples.csv      — per-sample detail
  epoch_progress.csv    — one row per epoch, all metrics (for trend tracking)
  epoch_N_complete.flag — written after each eval block (triggers local sync)
  ckpts/amharic_shunyabdu/
      epoch_5/model_last.pt + vocab.txt
      epoch_10/model_last.pt + vocab.txt
      ...
"""

import os, sys, gc, re, csv, time, json, shutil, subprocess, tempfile, io, importlib.util
import numpy as np
import torch
import soundfile as sf
import librosa
from datasets import load_dataset
from transformers import pipeline
from jiwer import wer, cer

# ── Config ────────────────────────────────────────────────────────────────────
TOTAL_EPOCHS    = 20
EVAL_INTERVAL   = 5       # evaluate every N epochs
N_EVAL_SAMPLES  = 50      # samples per dataset per eval run

BASE_DIR      = '/data/models/finetune'
RUN_ID        = 'run3'   # increment for each new training run (run1, run2, run3, ...)
# Where finetune_cli.py saves checkpoints (relative to F5-TTS install)
F5_CKPT_DIR   = '/app/F5-TTS/ckpts/amharic_combined'
# Our persistent storage on the data volume
CKPT_DIR      = os.path.join(BASE_DIR, 'ckpts', 'amharic_shunyabdu')
LOSS_CSV      = os.path.join(BASE_DIR, 'loss_log.csv')
EVAL_CSV      = os.path.join(BASE_DIR, f'eval_results_{RUN_ID}.csv')
PROGRESS_CSV  = os.path.join(BASE_DIR, f'epoch_progress_{RUN_ID}.csv')
SAMPLES_CSV   = os.path.join(BASE_DIR, f'eval_samples_{RUN_ID}.csv')
ALFFA_DIR     = '/workspace/ALFFA_PUBLIC/ASR/AMHARIC/data/test'
DEVICE        = 'cuda' if torch.cuda.is_available() else 'cpu'

# F5-TTS pretrained base (never the CV fine-tune — fresh start)
PRETRAINED    = '/data/models/finetune/ckpts/amharic_cv/pretrained_model_1250000.safetensors'
VOCAB_FILE    = '/data/models/f5tts_data/vocab.txt'
META_CSV      = '/data/models/f5tts_data/metadata.csv'
WAVE_DIR      = '/data/models/f5tts_data/wavs'

# Where finetune_cli.py will look for the preprocessed dataset
F5_DATA_DIR   = '/app/F5-TTS/data/amharic_combined_custom'

os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(F5_CKPT_DIR, exist_ok=True)

# ── Load normalizer ───────────────────────────────────────────────────────────
_NORM_PATHS = ['/app/amharic_tts_normalizer.py']
normalize_for_tts = lambda t: t
for _p in _NORM_PATHS:
    if os.path.isfile(_p):
        spec = importlib.util.spec_from_file_location('norm', _p)
        mod  = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        normalize_for_tts = mod.normalize_for_tts
        print(f'Normalizer loaded: {_p}')
        break

# ── CSV helpers ───────────────────────────────────────────────────────────────
LOSS_FIELDS    = ['Timestamp', 'Epoch', 'Step', 'Loss', 'Grad_Norm']

EVAL_FIELDS    = ['Epoch', 'Dataset', 'Model', 'Type',
                  'Avg MOS', 'WER', 'CER', 'Avg Latency (sec)', 'Avg RTF', 'N Samples', 'Status']

PROGRESS_FIELDS = ['Epoch', 'Checkpoint',
                   'Avg MOS', 'WER', 'CER', 'Avg Latency (sec)', 'Avg RTF',
                   'MOS (fleurs)',  'WER (fleurs)',  'CER (fleurs)',  'Latency (fleurs)',  'RTF (fleurs)',
                   'MOS (alffa)',   'WER (alffa)',   'CER (alffa)',   'Latency (alffa)',   'RTF (alffa)',
                   'MOS (chappM)',  'WER (chappM)',  'CER (chappM)',  'Latency (chappM)',  'RTF (chappM)',
                   'MOS (shunya)',  'WER (shunya)',  'CER (shunya)',  'Latency (shunya)',  'RTF (shunya)',
                   'N Datasets Evaluated', 'Timestamp']

SAMPLES_FIELDS = ['Epoch', 'Dataset', 'Sample_Index', 'Input_Text', 'ASR_Transcription',
                  'Sample_MOS', 'Sample_WER', 'Sample_CER', 'Latency (sec)', 'RTF', 'Audio_Duration']

def _ensure_header(path, fields):
    if not os.path.exists(path):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

def _append(path, fields, row):
    _ensure_header(path, fields)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=fields).writerow(row)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Data preparation & Training
# ═══════════════════════════════════════════════════════════════════════════════

def prep_f5tts_dataset():
    """
    Convert metadata.csv + WAVs to the HuggingFace Arrow format that
    finetune_cli.py / load_dataset('amharic_combined', 'custom') expects.

    Output: /app/F5-TTS/data/amharic_combined_custom/
                raw.arrow      ← HuggingFace ArrowWriter records
                duration.json  ← list of durations in seconds

    Skip if already done (idempotent).
    """
    from datasets.arrow_writer import ArrowWriter

    arrow_path = os.path.join(F5_DATA_DIR, 'raw.arrow')
    dur_path   = os.path.join(F5_DATA_DIR, 'duration.json')

    if os.path.isfile(arrow_path) and os.path.isfile(dur_path):
        print(f'F5-TTS dataset already prepped at {F5_DATA_DIR}  (skipping)')
        return

    print(f'Preparing F5-TTS Arrow dataset from {META_CSV} ...')
    os.makedirs(F5_DATA_DIR, exist_ok=True)

    rows = []
    durations = []

    with open(META_CSV, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or '|' not in line:
                continue
            audio_path, text = line.split('|', 1)
            audio_path = audio_path.strip()
            text = text.strip()
            if not os.path.isfile(audio_path):
                continue
            try:
                info = sf.info(audio_path)
                dur = info.duration
                if 0.3 <= dur <= 30.0:
                    rows.append({'audio_path': audio_path, 'text': text, 'duration': dur})
                    durations.append(dur)
            except Exception:
                continue

    print(f'  Writing {len(rows)} samples to {arrow_path} ...')
    with ArrowWriter(path=arrow_path) as writer:
        for row in rows:
            writer.write(row)
        writer.finalize()

    with open(dur_path, 'w', encoding='utf-8') as f:
        json.dump({'duration': durations}, f)

    total_h = sum(durations) / 3600
    print(f'  Done — {len(rows)} samples, {total_h:.1f} hours')


def parse_loss_line(line: str):
    """
    Extract (epoch, step, loss, grad_norm) from a F5-TTS training log line.
    Handles both formats:
      step: 1000 | epoch: 2 | loss: 0.3421 | grad_norm: 1.2345
      Epoch 6/10:  2%| ... | loss=0.578, update=49031]
    Returns None if no loss value found.
    """
    loss = grad = epoch = step = None

    m = re.search(r'loss[=:\s]+([0-9]+\.?[0-9]*)', line, re.IGNORECASE)
    if m: loss = float(m.group(1))

    m = re.search(r'grad_norm[=:\s]+([0-9]+\.?[0-9]*)', line, re.IGNORECASE)
    if m: grad = float(m.group(1))

    # tqdm format: "Epoch 6/10:"
    m = re.search(r'Epoch\s+([0-9]+)/', line)
    if m:
        epoch = int(m.group(1))
    else:
        m = re.search(r'epoch[=:\s]+([0-9]+)', line, re.IGNORECASE)
        if m: epoch = int(m.group(1))

    # tqdm format uses "update=49031"
    m = re.search(r'update[=:\s]+([0-9]+)', line, re.IGNORECASE)
    if m:
        step = int(m.group(1))
    else:
        m = re.search(r'step[=:\s]+([0-9]+)', line, re.IGNORECASE)
        if m: step = int(m.group(1))

    if loss is not None:
        return epoch, step, loss, grad
    return None


def run_training_block(block_num: int, start_epoch: int, end_epoch: int,
                       is_first_block: bool):
    """
    Run one training block via accelerate launch + finetune_cli.py.
    block_num     : 1-indexed block number (for display)
    start_epoch   : first epoch of this block
    end_epoch     : last epoch of this block
    is_first_block: True  → --finetune --pretrain <path> (load pretrained weights)
                    False → auto-resume from F5_CKPT_DIR/model_last.pt
    """
    block_epochs = end_epoch - start_epoch + 1

    print(f'\n{"="*70}')
    print(f'TRAINING BLOCK {block_num}: epochs {start_epoch}–{end_epoch}  ({block_epochs} epochs)')
    print(f'Resume: {"pretrained base" if is_first_block else "model_last.pt"}')
    print(f'{"="*70}')

    env = os.environ.copy()
    env.pop('PYTHONHASHSEED', None)  # prevent invalid seed inherited from previous accelerate block
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

    cmd = [
        'accelerate', 'launch', '--mixed_precision=fp16',
        '/app/F5-TTS/src/f5_tts/train/finetune_cli.py',
        '--exp_name',           'F5TTS_v1_Base',
        '--dataset_name',       'amharic_combined',
        '--tokenizer',          'custom',
        '--tokenizer_path',     VOCAB_FILE,
        '--epochs',             str(end_epoch),   # cumulative total; lets trainer resume correctly
        '--batch_size_per_gpu', '8000',
        '--batch_size_type',    'frame',
        '--max_samples',        '64',
        '--learning_rate',      '1e-4',
        '--num_warmup_updates', '2000',
        '--save_per_updates',   '2000',
        '--keep_last_n_checkpoints', '2',
        '--last_per_updates',   '2000',
    ]

    if is_first_block:
        # Load pretrained base weights and start fine-tuning
        cmd += ['--finetune', '--pretrain', PRETRAINED]
    else:
        # Restore latest saved checkpoint into ephemeral F5_CKPT_DIR so
        # finetune_cli.py can auto-resume (the dir is wiped on container restart)
        if not os.path.isfile(os.path.join(F5_CKPT_DIR, 'model_last.pt')):
            # Find the highest epoch checkpoint available
            available = sorted([
                int(d.replace('epoch_', ''))
                for d in os.listdir(CKPT_DIR)
                if d.startswith('epoch_') and
                   os.path.isfile(os.path.join(CKPT_DIR, d, 'model_last.pt'))
            ]) if os.path.isdir(CKPT_DIR) else []
            if not available:
                raise FileNotFoundError(
                    f'Cannot resume block {block_num}: no checkpoints found in {CKPT_DIR}'
                )
            latest_epoch = available[-1]
            src = os.path.join(CKPT_DIR, f'epoch_{latest_epoch}', 'model_last.pt')
            os.makedirs(F5_CKPT_DIR, exist_ok=True)
            print(f'  Restoring epoch_{latest_epoch} checkpoint → {F5_CKPT_DIR}/')
            shutil.copy2(src, os.path.join(F5_CKPT_DIR, 'model_last.pt'))

    print(f'Command: {" ".join(cmd)}\n')

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    for line in proc.stdout:
        line = line.rstrip()
        print(line)

        parsed = parse_loss_line(line)
        if parsed:
            ep, st, lo, gn = parsed
            _append(LOSS_CSV, LOSS_FIELDS, {
                'Timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
                'Epoch':     ep if ep is not None else f'{start_epoch}-{end_epoch}',
                'Step':      st or '',
                'Loss':      round(lo, 6),
                'Grad_Norm': round(gn, 4) if gn else '',
            })

    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f'Training block {block_num} failed (exit code {proc.returncode})')


def save_epoch_checkpoint(epoch: int) -> str:
    """
    Copy model_last.pt to epoch_N/ on the persistent volume, then delete
    the previous epoch's checkpoint to keep disk usage to one checkpoint (~5 GB)
    at a time.
    Returns path to saved checkpoint.
    """
    src = os.path.join(F5_CKPT_DIR, 'model_last.pt')
    if not os.path.isfile(src):
        raise FileNotFoundError(f'model_last.pt not found at {src}')

    dst_dir = os.path.join(CKPT_DIR, f'epoch_{epoch}')
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, 'model_last.pt')

    print(f'  Copying checkpoint to {dst_dir}/ ...')
    shutil.copy2(src, dst)

    if os.path.isfile(VOCAB_FILE):
        shutil.copy2(VOCAB_FILE, os.path.join(dst_dir, 'vocab.txt'))

    size_gb = os.path.getsize(dst) / 1024**3
    print(f'  Saved ({size_gb:.1f} GB)')

    # Delete previous epoch checkpoint to free disk space
    prev_epoch = epoch - EVAL_INTERVAL
    if prev_epoch > 0:
        prev_dir = os.path.join(CKPT_DIR, f'epoch_{prev_epoch}')
        if os.path.isdir(prev_dir):
            shutil.rmtree(prev_dir)
            print(f'  Deleted previous checkpoint: {prev_dir}/')

    return dst


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Evaluation
# ═══════════════════════════════════════════════════════════════════════════════

EVAL_DATASETS = [
    {
        'name':         'google/fleurs (am_et) [test]',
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
        'name':         'chappM/amharic-bdu-asr [test]',
        'loader':       'hf',
        'hf_name':      'chappM/amharic-bdu-asr',
        'hf_config':    None,
        'split':        'test',
        'audio_fields': ['audio'],
        'text_fields':  ['sentence', 'transcript', 'text'],
    },
    {
        'name':         'shunyalabs/amharic-speech-dataset [test]',
        'loader':       'hf',
        'hf_name':      'shunyalabs/amharic-speech-dataset',
        'hf_config':    None,
        'split':        'test',
        'audio_fields': ['audio'],
        'text_fields':  ['sentence', 'transcript', 'text'],
    },
]


def clone_alffa():
    if os.path.isdir(ALFFA_DIR):
        return
    print('Cloning ALFFA_PUBLIC...')
    subprocess.run(['git', 'clone', '--no-checkout', '--depth', '1', '--filter=blob:none',
                    'https://github.com/besacier/ALFFA_PUBLIC.git', '/workspace/ALFFA_PUBLIC'], check=True)
    subprocess.run(['git', '-C', '/workspace/ALFFA_PUBLIC', 'sparse-checkout', 'init'], check=True)
    subprocess.run(['git', '-C', '/workspace/ALFFA_PUBLIC', 'sparse-checkout', 'set',
                    'ASR/AMHARIC/data/test'], check=True)
    subprocess.run(['git', '-C', '/workspace/ALFFA_PUBLIC', 'checkout'], check=True)


def load_hf_samples(ds_cfg, n):
    kwargs = dict(split=ds_cfg['split'], streaming=True, trust_remote_code=True)
    if ds_cfg.get('hf_config'):
        kwargs['name'] = ds_cfg['hf_config']
    ds = load_dataset(ds_cfg['hf_name'], **kwargs)
    raw = list(ds.take((n + 1) * 2))
    samples = []
    for row in raw:
        if len(samples) >= n + 1: break
        text  = next((row.get(f) for f in ds_cfg['text_fields']  if row.get(f)), None)
        audio = next((row.get(f) for f in ds_cfg['audio_fields'] if row.get(f) is not None), None)
        if text and audio is not None:
            samples.append({'audio': audio, 'text': text})
    return samples


def load_alffa_samples(n):
    text_file = os.path.join(ALFFA_DIR, 'text')
    transcripts = {}
    with open(text_file, encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                transcripts[parts[0]] = parts[1]
    wav_map = {}
    for root, _, files in os.walk(ALFFA_DIR):
        for fname in files:
            if fname.lower().endswith('.wav'):
                wav_map[os.path.splitext(fname)[0]] = os.path.join(root, fname)
    samples = []
    for uid, text in transcripts.items():
        if len(samples) >= n + 1: break
        if uid in wav_map:
            arr, sr = sf.read(wav_map[uid])
            samples.append({'audio': {'array': arr, 'sampling_rate': sr}, 'text': text})
    return samples


def get_audio_16k(audio_obj):
    if isinstance(audio_obj, dict):
        arr = np.array(audio_obj['array'], dtype=np.float32)
        sr  = int(audio_obj.get('sampling_rate', 16000))
    else:
        arr, sr = sf.read(io.BytesIO(audio_obj) if isinstance(audio_obj, bytes) else audio_obj)
        arr = np.array(arr, dtype=np.float32)
    if arr.ndim > 1: arr = arr.mean(axis=1)
    if sr != 16000:  arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
    return arr


def load_evaluators():
    """
    Load UTMOS (MOS) and shook-medium-amharic-2k (WER/CER).
    Called ONLY after training completes each block — freed before next training block.
    GPU memory is fully available to the trainer between eval windows.
    """
    print('  Loading UTMOS (MOS scoring)...')
    utmos = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True)
    utmos = utmos.to(DEVICE).eval()

    print('  Loading b1n1yam/shook-medium-amharic-2k (WER/CER — transcribes synthesised audio)...')
    asr_pipe = pipeline(
        task='automatic-speech-recognition',
        model='b1n1yam/shook-medium-amharic-2k',
        device=DEVICE,
        generate_kwargs={'language': 'am', 'task': 'transcribe'},
    )

    return {'utmos': utmos, 'asr_pipe': asr_pipe}


def free_evaluators(evaluators):
    del evaluators['utmos'], evaluators['asr_pipe']
    gc.collect(); torch.cuda.empty_cache()


def load_f5model(ckpt_path):
    from f5_tts.api import F5TTS
    return F5TTS(model='F5TTS_v1_Base', ckpt_file=ckpt_path, vocab_file=VOCAB_FILE)


def free_f5model(model):
    del model; gc.collect(); torch.cuda.empty_cache()


def run_evaluation(epoch: int, ckpt_path: str, evaluators: dict):
    """
    Evaluate the saved epoch checkpoint across all held-out test datasets.
    Metrics: MOS (UTMOS), WER/CER (MMS-1b-all ASR), Latency, RTF.

    Writes:
      eval_results.csv   — per-dataset per-epoch row
      eval_samples.csv   — per-sample detail
      epoch_progress.csv — one summary row per epoch (trend tracking)
      epoch_N_complete.flag — triggers local sync_results.sh
    """
    print(f'\n{"─"*70}')
    print(f'EVALUATION — Epoch {epoch}  |  Checkpoint: {ckpt_path}')
    print(f'{"─"*70}')

    model_label = f'F5TTS-amharic (epoch {epoch})'
    avg = lambda l: round(sum(l) / len(l), 4) if l else None

    print('  Loading F5-TTS checkpoint for inference...')
    f5model = load_f5model(ckpt_path)

    ds_results = {}
    all_mos, all_wer, all_cer, all_lat, all_rtf = [], [], [], [], []

    for ds_cfg in EVAL_DATASETS:
        ds_name = ds_cfg['name']
        ds_key  = ('fleurs' if 'fleurs' in ds_name.lower() else
                   'alffa'  if 'alffa'  in ds_name.lower() else
                   'chappM' if 'chappm' in ds_name.lower() else
                   'shunya')

        print(f'\n  [{ds_key}] {ds_name}')

        mos_l, wer_l, cer_l, lat_l, rtf_l = [], [], [], [], []

        try:
            samples = (load_alffa_samples(N_EVAL_SAMPLES)
                       if ds_cfg['loader'] == 'alffa'
                       else load_hf_samples(ds_cfg, N_EVAL_SAMPLES))

            ref_arr  = get_audio_16k(samples[0]['audio'])
            ref_dur  = len(ref_arr) / 16000
            ref_tmp  = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
            sf.write(ref_tmp.name, ref_arr, 16000)
            ref_tmp.close()
            ref_text     = samples[0]['text']
            eval_samples = samples[1:N_EVAL_SAMPLES + 1]

            print(f'  Reference: "{ref_text[:70]}"')
            print(f'  Evaluating {len(eval_samples)} samples...')

            for i, s in enumerate(eval_samples):
                raw_text  = s['text']
                norm_text = normalize_for_tts(raw_text)

                try:
                    t0 = time.perf_counter()
                    audio_np, sr, _ = f5model.infer(
                        ref_file=ref_tmp.name,
                        ref_text=ref_text,
                        gen_text=norm_text,
                        nfe_step=32,
                        speed=1.0,
                    )
                    latency = time.perf_counter() - t0
                    audio_np = np.array(audio_np, dtype=np.float32)
                    if sr != 16000:
                        audio_np = librosa.resample(audio_np, orig_sr=sr, target_sr=16000)

                    dur = len(audio_np) / 16000
                    rtf = latency / max(ref_dur, 1e-6)

                    # ── MOS via UTMOS ──────────────────────────────────────────
                    wav_t = torch.tensor(audio_np).unsqueeze(0).to(DEVICE)
                    with torch.no_grad():
                        mos_score = float(evaluators['utmos'](wav_t, 16000).item())

                    # ── WER / CER: transcribe synthesised audio with shook-medium ─
                    result   = evaluators['asr_pipe']({'raw': audio_np, 'sampling_rate': 16000})
                    asr_text = result['text'].strip()

                    s_wer = round(wer(raw_text, asr_text), 4)
                    s_cer = round(cer(raw_text, asr_text), 4)

                    mos_l.append(mos_score); wer_l.append(s_wer); cer_l.append(s_cer)
                    lat_l.append(latency);   rtf_l.append(rtf)

                    _append(SAMPLES_CSV, SAMPLES_FIELDS, {
                        'Epoch':             epoch,
                        'Dataset':           ds_name,
                        'Sample_Index':      i + 1,
                        'Input_Text':        raw_text,
                        'ASR_Transcription': asr_text,
                        'Sample_MOS':        round(mos_score, 4),
                        'Sample_WER':        s_wer,
                        'Sample_CER':        s_cer,
                        'Latency (sec)':     round(latency, 4),
                        'RTF':               round(rtf, 4),
                        'Audio_Duration':    round(dur, 4),
                    })

                    if (i + 1) % 10 == 0 or i == 0:
                        print(f'    [{i+1:02d}/{len(eval_samples)}] '
                              f'MOS={mos_score:.2f}  WER={s_wer:.3f}  CER={s_cer:.3f}  '
                              f'lat={latency:.2f}s  RTF={rtf:.2f}')

                except Exception as e:
                    print(f'    [sample {i+1}] ERROR: {e}')

            os.unlink(ref_tmp.name)

        except Exception as e:
            print(f'  FAILED loading {ds_name}: {e}')

        status = 'OK' if mos_l else 'FAILED'
        _append(EVAL_CSV, EVAL_FIELDS, {
            'Epoch':             epoch,
            'Dataset':           ds_name,
            'Model':             model_label,
            'Type':              'f5tts',
            'Avg MOS':           avg(mos_l) or '',
            'WER':               avg(wer_l) or '',
            'CER':               avg(cer_l) or '',
            'Avg Latency (sec)': avg(lat_l) or '',
            'Avg RTF':           avg(rtf_l) or '',
            'N Samples':         len(mos_l),
            'Status':            status,
        })

        if mos_l:
            ds_results[ds_key] = {
                'avg_mos': avg(mos_l), 'wer': avg(wer_l), 'cer': avg(cer_l),
                'latency': avg(lat_l), 'rtf': avg(rtf_l),
            }
            all_mos.extend(mos_l); all_wer.extend(wer_l); all_cer.extend(cer_l)
            all_lat.extend(lat_l); all_rtf.extend(rtf_l)
            print(f'\n  ✓ [{ds_key}]  MOS={avg(mos_l):.4f}  WER={avg(wer_l):.4f}  '
                  f'CER={avg(cer_l):.4f}  Lat={avg(lat_l):.2f}s  RTF={avg(rtf_l):.2f}  N={len(mos_l)}')

    # ── epoch_progress.csv — one row per epoch ────────────────────────────────
    def _ds(key, metric):
        return ds_results.get(key, {}).get(metric, '')

    _append(PROGRESS_CSV, PROGRESS_FIELDS, {
        'Epoch':                  epoch,
        'Checkpoint':             ckpt_path,
        'Avg MOS':                avg(all_mos) or '',
        'WER':                    avg(all_wer) or '',
        'CER':                    avg(all_cer) or '',
        'Avg Latency (sec)':      avg(all_lat) or '',
        'Avg RTF':                avg(all_rtf) or '',
        'MOS (fleurs)':           _ds('fleurs', 'avg_mos'),
        'WER (fleurs)':           _ds('fleurs', 'wer'),
        'CER (fleurs)':           _ds('fleurs', 'cer'),
        'Latency (fleurs)':       _ds('fleurs', 'latency'),
        'RTF (fleurs)':           _ds('fleurs', 'rtf'),
        'MOS (alffa)':            _ds('alffa',  'avg_mos'),
        'WER (alffa)':            _ds('alffa',  'wer'),
        'CER (alffa)':            _ds('alffa',  'cer'),
        'Latency (alffa)':        _ds('alffa',  'latency'),
        'RTF (alffa)':            _ds('alffa',  'rtf'),
        'MOS (chappM)':           _ds('chappM', 'avg_mos'),
        'WER (chappM)':           _ds('chappM', 'wer'),
        'CER (chappM)':           _ds('chappM', 'cer'),
        'Latency (chappM)':       _ds('chappM', 'latency'),
        'RTF (chappM)':           _ds('chappM', 'rtf'),
        'MOS (shunya)':           _ds('shunya', 'avg_mos'),
        'WER (shunya)':           _ds('shunya', 'wer'),
        'CER (shunya)':           _ds('shunya', 'cer'),
        'Latency (shunya)':       _ds('shunya', 'latency'),
        'RTF (shunya)':           _ds('shunya', 'rtf'),
        'N Datasets Evaluated':   len(ds_results),
        'Timestamp':              time.strftime('%Y-%m-%dT%H:%M:%S'),
    })

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f'\n{"═"*70}')
    print(f'EPOCH {epoch} SUMMARY')
    print(f'{"─"*70}')
    print(f'  {"Dataset":<30} {"MOS":>6}  {"WER":>6}  {"CER":>6}  {"Latency":>8}  {"RTF":>5}')
    print(f'  {"─"*72}')
    for ds_key, r in ds_results.items():
        print(f'  {ds_key:<30} {r["avg_mos"]:>6.4f}  {r["wer"]:>6.4f}  {r["cer"]:>6.4f}  '
              f'{r["latency"]:>7.2f}s  {r["rtf"]:>5.2f}')
    if all_mos:
        print(f'  {"─"*72}')
        print(f'  {"AVERAGE":<30} {avg(all_mos):>6.4f}  {avg(all_wer):>6.4f}  {avg(all_cer):>6.4f}  '
              f'{avg(all_lat):>7.2f}s  {avg(all_rtf):>5.2f}')
    print(f'{"═"*70}')

    free_f5model(f5model)

    # ── Flag file — triggers sync_results.sh on local machine ────────────────
    flag_path = os.path.join(BASE_DIR, f'epoch_{epoch}_complete.flag')
    with open(flag_path, 'w') as f:
        f.write(f'epoch={epoch}\ntimestamp={time.strftime("%Y-%m-%dT%H:%M:%S")}\n'
                f'checkpoint={ckpt_path}\n'
                f'avg_mos={avg(all_mos) or "N/A"}\n'
                f'wer={avg(all_wer) or "N/A"}\n'
                f'cer={avg(all_cer) or "N/A"}\n')
    print(f'\nFlag written: {flag_path}  (sync_results.sh will detect and pull)')


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Orchestration
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print('=' * 70)
    print(f'F5-TTS Amharic Orchestrator')
    print(f'Total epochs: {TOTAL_EPOCHS}  |  Eval every: {EVAL_INTERVAL} epochs')
    print(f'Device: {DEVICE}')
    print('=' * 70)

    clone_alffa()

    # Convert metadata.csv → F5-TTS Arrow format (once, idempotent)
    prep_f5tts_dataset()

    n_blocks = TOTAL_EPOCHS // EVAL_INTERVAL

    for block in range(n_blocks):
        start_epoch  = block * EVAL_INTERVAL + 1
        end_epoch    = (block + 1) * EVAL_INTERVAL
        is_first     = (block == 0)

        # Skip already-completed blocks (resume after crash)
        flag_path = os.path.join(BASE_DIR, f'epoch_{end_epoch}_complete.flag')
        if os.path.isfile(flag_path):
            print(f'\nBlock {block+1}/{n_blocks} (epochs {start_epoch}–{end_epoch}) already complete — skipping.')
            continue

        # ── Train (evaluators NOT in memory during training) ──────────────────
        run_training_block(block + 1, start_epoch, end_epoch, is_first)

        # ── Save epoch checkpoint to persistent volume ────────────────────────
        ckpt_path = save_epoch_checkpoint(end_epoch)

        # ── Evaluate using saved checkpoint ───────────────────────────────────
        # Evaluators loaded here, used, then freed before next training block
        print('\nLoading evaluators for epoch evaluation...')
        evaluators = load_evaluators()
        run_evaluation(end_epoch, ckpt_path, evaluators)
        free_evaluators(evaluators)
        gc.collect(); torch.cuda.empty_cache()

        print(f'\nBlock {block+1}/{n_blocks} complete.  Checkpoint: {ckpt_path}')

    print('\n' + '=' * 70)
    print(f'All {TOTAL_EPOCHS} epochs complete.')
    print(f'Checkpoints: {CKPT_DIR}')
    print(f'Results:     {BASE_DIR}')
    print('=' * 70)


if __name__ == '__main__':
    main()
