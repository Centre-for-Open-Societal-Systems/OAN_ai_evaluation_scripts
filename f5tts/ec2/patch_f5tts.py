#!/usr/bin/env python3
"""
Patch F5-TTS utils_infer.py at build time to allow loading checkpoints
with a different vocab size (e.g. fine-tuned on a subset with fewer chars).

Changes made:
  1. Injects _load_state_dict_flexible() helper before load_checkpoint().
  2. Replaces both model.load_state_dict(checkpoint["model_state_dict"]) calls
     with _load_state_dict_flexible() so vocab-size mismatches are handled by
     copying the trained rows and padding extras with random init (strict=False).
  3. Switches torch.load to weights_only=False so custom checkpoint formats work.
"""
import sys

PATH = '/app/F5-TTS/src/f5_tts/infer/utils_infer.py'

with open(PATH) as f:
    src = f.read()

# ── 1. inject helper function ────────────────────────────────────────────────

HELPER = '''
def _load_state_dict_flexible(model, state_dict):
    """Load state_dict, expanding embedding tables that differ in first dim."""
    target = model.state_dict()
    to_load = {}
    skipped = []
    for k, v in state_dict.items():
        if k not in target:
            skipped.append(k)
            continue
        if target[k].shape == v.shape:
            to_load[k] = v.to(dtype=target[k].dtype) if hasattr(v, 'to') else v
        elif v.ndim == target[k].ndim and v.shape[1:] == target[k].shape[1:]:
            # First dim mismatch (e.g. text embedding); copy trained rows, pad rest
            t = target[k].clone()
            n = min(v.shape[0], t.shape[0])
            t[:n] = v[:n].to(dtype=t.dtype)
            to_load[k] = t
            print(f"  [patch] resized {k}: {list(v.shape)} -> {list(t.shape)}, copied {n} rows")
        else:
            skipped.append(f"{k}: {list(v.shape)} vs {list(target[k].shape)}")
    if skipped:
        print(f"  [patch] skipped {len(skipped)} keys: {skipped[:3]}")
    model.load_state_dict(to_load, strict=False)

'''

ANCHOR = 'def load_checkpoint('
assert ANCHOR in src, f"'{ANCHOR}' not found in {PATH}"
src = src.replace(ANCHOR, HELPER + ANCHOR, 1)

# ── 2. replace load_state_dict calls inside load_checkpoint ──────────────────

OLD_EMA  = 'model.load_state_dict(checkpoint["model_state_dict"])\n    else:'
NEW_EMA  = '_load_state_dict_flexible(model, checkpoint["model_state_dict"])\n    else:'

OLD_ELSE = ('        if ckpt_type == "safetensors":\n'
            '            checkpoint = {"model_state_dict": checkpoint}\n'
            '        model.load_state_dict(checkpoint["model_state_dict"])')
NEW_ELSE = ('        if ckpt_type == "safetensors":\n'
            '            checkpoint = {"model_state_dict": checkpoint}\n'
            '        _load_state_dict_flexible(model, checkpoint["model_state_dict"])')

assert OLD_EMA  in src, f"EMA load_state_dict pattern not found"
assert OLD_ELSE in src, f"else load_state_dict pattern not found"

src = src.replace(OLD_EMA,  NEW_EMA,  1)
src = src.replace(OLD_ELSE, NEW_ELSE, 1)

# ── 3. switch weights_only=True → False ──────────────────────────────────────

src = src.replace(
    'checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)',
    'checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)',
)

with open(PATH, 'w') as f:
    f.write(src)

print(f"Patched {PATH} successfully.")

# ── Patch trainer.py — fix strict load_state_dict for vocab-size mismatches ──

TRAINER_PATH = '/app/F5-TTS/src/f5_tts/model/trainer.py'

TRAINER_HELPER = '''
def _load_state_dict_flexible(model, state_dict):
    """Load state_dict, expanding embedding tables that differ in first dim."""
    target = model.state_dict()
    to_load = {}
    skipped = []
    for k, v in state_dict.items():
        if k not in target:
            skipped.append(k)
            continue
        if target[k].shape == v.shape:
            to_load[k] = v.to(dtype=target[k].dtype) if hasattr(v, 'to') else v
        elif v.ndim == target[k].ndim and v.shape[1:] == target[k].shape[1:]:
            t = target[k].clone()
            n = min(v.shape[0], t.shape[0])
            t[:n] = v[:n].to(dtype=t.dtype)
            to_load[k] = t
            print(f"  [patch] resized {k}: {list(v.shape)} -> {list(t.shape)}, copied {n} rows")
        else:
            skipped.append(f"{k}: {list(v.shape)} vs {list(target[k].shape)}")
    if skipped:
        print(f"  [patch] skipped {len(skipped)} keys: {skipped[:3]}")
    model.load_state_dict(to_load, strict=False)

'''

with open(TRAINER_PATH) as f:
    trainer_src = f.read()

# Inject helper before the class definition
TRAINER_ANCHOR = 'class Trainer:'
assert TRAINER_ANCHOR in trainer_src, f"'{TRAINER_ANCHOR}' not found in {TRAINER_PATH}"
trainer_src = trainer_src.replace(TRAINER_ANCHOR, TRAINER_HELPER + TRAINER_ANCHOR, 1)

# Patch ema_model.load_state_dict
OLD_EMA_LOAD = 'self.ema_model.load_state_dict(checkpoint["ema_model_state_dict"])'
NEW_EMA_LOAD = '_load_state_dict_flexible(self.ema_model, checkpoint["ema_model_state_dict"])'
assert OLD_EMA_LOAD in trainer_src, f"ema load_state_dict not found in trainer.py"
trainer_src = trainer_src.replace(OLD_EMA_LOAD, NEW_EMA_LOAD, 1)

# Patch all model.load_state_dict occurrences (appears twice: in if-branch and else-branch)
OLD_MODEL_LOAD = 'self.accelerator.unwrap_model(self.model).load_state_dict(checkpoint["model_state_dict"])'
NEW_MODEL_LOAD = '_load_state_dict_flexible(self.accelerator.unwrap_model(self.model), checkpoint["model_state_dict"])'
count = trainer_src.count(OLD_MODEL_LOAD)
assert count >= 1, f"model load_state_dict not found in trainer.py"
trainer_src = trainer_src.replace(OLD_MODEL_LOAD, NEW_MODEL_LOAD)  # replace ALL occurrences
print(f"  Patched {count} model.load_state_dict call(s) in trainer.py")

with open(TRAINER_PATH, 'w') as f:
    f.write(trainer_src)

print(f"Patched {TRAINER_PATH} successfully.")

# ── Patch trainer.py — reduce DataLoader workers from 16 → 2 ─────────────────
# Default num_workers=16 causes OOM on instances with ≤16GB RAM (e.g. g5.xlarge)

OLD_WORKERS = 'def train(self, train_dataset: Dataset, num_workers=16, resumable_with_seed: int = None):'
NEW_WORKERS = 'def train(self, train_dataset: Dataset, num_workers=2, resumable_with_seed: int = None):'

with open(TRAINER_PATH) as f:
    trainer_src = f.read()

assert OLD_WORKERS in trainer_src, f"num_workers=16 pattern not found in trainer.py (already patched?)"
trainer_src = trainer_src.replace(OLD_WORKERS, NEW_WORKERS, 1)

with open(TRAINER_PATH, 'w') as f:
    f.write(trainer_src)

print(f"  Patched num_workers 16 -> 2 in {TRAINER_PATH}")
