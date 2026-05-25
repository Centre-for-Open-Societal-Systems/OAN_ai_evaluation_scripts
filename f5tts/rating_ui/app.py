#!/usr/bin/env python3
"""
F5-TTS Human Rating UI
- Language: English / Amharic
- Model: selectable per language
- Reference audio: auto-pulled from shunyalabs HF dataset (Amharic) or cached WAV (English)
- Ratings saved to CSV

Single config.json for both local and Docker.
Override paths with env vars:
  CHECKPOINTS_DIR  (default: config.json "checkpoints_dir")
  REF_CACHE_DIR    (default: ./ref_cache)
  RATINGS_DIR      (default: ./ratings)
"""

import json
import csv
import os
import datetime
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf

# ── Path resolution ───────────────────────────────────────────────────────────

APP_DIR = Path(__file__).parent
CONFIG_PATH = APP_DIR / "config.json"

with open(CONFIG_PATH, encoding="utf-8") as f:
    cfg = json.load(f)

CHECKPOINTS_DIR = Path(os.environ.get("CHECKPOINTS_DIR", cfg["checkpoints_dir"]))
REF_CACHE_DIR   = Path(os.environ.get("REF_CACHE_DIR",   str(APP_DIR / "ref_cache")))
RATINGS_DIR     = Path(os.environ.get("RATINGS_DIR",     str(APP_DIR / "ratings")))

REF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
RATINGS_DIR.mkdir(parents=True, exist_ok=True)

RATINGS_CSV = RATINGS_DIR / cfg["ratings_csv"]
CSV_FIELDS  = ["timestamp", "language", "model", "input_text", "rating", "comment"]


def _ckpt_path(epoch_dir: str):
    return str(CHECKPOINTS_DIR / epoch_dir / "model_last.pt")

def _vocab_path(epoch_dir: str):
    return str(CHECKPOINTS_DIR / epoch_dir / "vocab.txt")


# ── Reference audio ───────────────────────────────────────────────────────────

def _fetch_amharic_ref():
    ref_cfg    = cfg["reference"]["amharic"]
    audio_path = REF_CACHE_DIR / ref_cfg["cache_audio"]
    text_path  = REF_CACHE_DIR / ref_cfg["cache_text"]

    if audio_path.exists() and text_path.exists():
        return str(audio_path), text_path.read_text(encoding="utf-8").strip()

    print("Fetching Amharic reference from shunyalabs HF dataset...")
    from datasets import load_dataset
    ds = load_dataset(ref_cfg["hf_dataset"], split=ref_cfg["hf_split"],
                      streaming=True)
    ds = ds.skip(ref_cfg["hf_skip"])
    sample = next(iter(ds))

    audio = sample["audio"]
    arr   = np.array(audio["array"], dtype=np.float32)
    sr    = audio["sampling_rate"]
    text  = sample.get("sentence") or sample.get("transcript") or sample.get("text", "")

    sf.write(str(audio_path), arr, sr)
    text_path.write_text(text, encoding="utf-8")
    print(f"Amharic ref cached → {audio_path}")
    return str(audio_path), text


def _fetch_english_ref():
    ref_cfg    = cfg["reference"]["english"]
    audio_path = REF_CACHE_DIR / ref_cfg["cache_audio"]
    text_path  = REF_CACHE_DIR / ref_cfg["cache_text"]

    if audio_path.exists() and text_path.exists():
        return str(audio_path), text_path.read_text(encoding="utf-8").strip()

    print(f"WARNING: English reference WAV not found at {audio_path}")
    print("Place a WAV + matching .txt in ref_cache/ and restart.")
    return None, ref_cfg.get("fallback_text", "Hello world.")


print("Preparing reference audio...")
REFS = {
    "amharic": _fetch_amharic_ref(),
    "english":  _fetch_english_ref(),
}
print("References ready.")


# ── Model cache ───────────────────────────────────────────────────────────────

_model_cache: dict = {}

def get_model(language: str, model_key: str):
    cache_key = f"{language}:{model_key}"
    if cache_key in _model_cache:
        return _model_cache[cache_key]

    from f5_tts.api import F5TTS
    epoch_dir = cfg["models"][language][model_key]

    print(f"Loading [{cache_key}]...")
    kwargs = dict(model="F5TTS_v1_Base")
    if epoch_dir:                              # None → English base, no custom ckpt
        kwargs["ckpt_file"]  = _ckpt_path(epoch_dir)
        kwargs["vocab_file"] = _vocab_path(epoch_dir)

    model = F5TTS(**kwargs)
    _model_cache[cache_key] = model
    print(f"[{cache_key}] ready.")
    return model


# ── Dropdown helpers ──────────────────────────────────────────────────────────

LANG_CHOICES  = list(cfg["models"].keys())
MODEL_CHOICES = {lang: list(cfg["models"][lang].keys()) for lang in LANG_CHOICES}


def update_model_choices(language):
    choices = MODEL_CHOICES[language]
    return gr.update(choices=choices, value=choices[0])


# ── Synthesis ─────────────────────────────────────────────────────────────────

def synthesize(language: str, model_key: str, text: str):
    if not text or not text.strip():
        return None, "Please enter some text."

    ref_audio, ref_text = REFS[language]
    if not ref_audio or not os.path.isfile(ref_audio):
        return None, f"Reference audio missing for {language}. See console for instructions."

    try:
        model    = get_model(language, model_key)
        audio_np, sr, _ = model.infer(
            ref_file=ref_audio,
            ref_text=ref_text,
            gen_text=text.strip(),
            nfe_step=cfg.get("nfe_steps", 32),
            speed=cfg.get("speed", 1.0),
        )
        audio_np = np.array(audio_np, dtype=np.float32)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=str(APP_DIR))
        sf.write(tmp.name, audio_np, sr)
        tmp.close()
        return tmp.name, "Audio ready — listen then submit your rating."
    except Exception as e:
        return None, f"Synthesis failed: {e}"


# ── Rating ────────────────────────────────────────────────────────────────────

def submit_rating(language, model_key, text, audio_path, rating, comment):
    if not audio_path:
        return "Generate audio first."
    if not rating:
        return "Select a rating (1–5)."

    write_header = not RATINGS_CSV.exists()
    with open(RATINGS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow({
            "timestamp":  datetime.datetime.now().isoformat(timespec="seconds"),
            "language":   language,
            "model":      model_key,
            "input_text": text.strip(),
            "rating":     rating,
            "comment":    comment.strip() if comment else "",
        })
    return f"Rating {rating}/5 saved. Thank you!"


def load_ratings():
    if not RATINGS_CSV.exists():
        return []
    with open(RATINGS_CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ── Gradio UI ─────────────────────────────────────────────────────────────────

with gr.Blocks(title="F5-TTS Rating") as demo:
    gr.Markdown("# F5-TTS — Human Evaluation")

    with gr.Row():
        lang_dd  = gr.Dropdown(choices=LANG_CHOICES, value=LANG_CHOICES[0],
                               label="Language", scale=1)
        model_dd = gr.Dropdown(choices=MODEL_CHOICES[LANG_CHOICES[0]],
                               value=MODEL_CHOICES[LANG_CHOICES[0]][0],
                               label="Model / Checkpoint", scale=2)

    lang_dd.change(fn=update_model_choices, inputs=[lang_dd], outputs=[model_dd])

    with gr.Row():
        with gr.Column(scale=2):
            text_input = gr.Textbox(label="Text to synthesize",
                                    placeholder="ዓለም ሰላም ይሁን  /  Hello world",
                                    lines=3)
            synth_btn  = gr.Button("Generate Speech", variant="primary")
            status_box = gr.Textbox(label="Status", interactive=False, lines=1)
        with gr.Column(scale=2):
            audio_out  = gr.Audio(label="Generated Audio", type="filepath",
                                  interactive=False)

    gr.Markdown("### Rate the audio")
    with gr.Row():
        rating_radio = gr.Radio(choices=[1, 2, 3, 4, 5], type="value",
                                label="Quality  (1 = very bad · 5 = excellent)")
        comment_box  = gr.Textbox(label="Comment (optional)", lines=2)

    submit_btn = gr.Button("Submit Rating", variant="secondary")
    result_box = gr.Textbox(label="", interactive=False, lines=1)

    gr.Markdown("---")
    with gr.Accordion("View submitted ratings", open=False):
        refresh_btn   = gr.Button("Refresh")
        ratings_table = gr.Dataframe(headers=CSV_FIELDS, wrap=True)

    audio_state = gr.State(value=None)

    def _synthesize(lang, model_key, text):
        path, msg = synthesize(lang, model_key, text)
        return path, path, msg

    synth_btn.click(fn=_synthesize,
                    inputs=[lang_dd, model_dd, text_input],
                    outputs=[audio_out, audio_state, status_box])

    submit_btn.click(fn=submit_rating,
                     inputs=[lang_dd, model_dd, text_input, audio_state, rating_radio, comment_box],
                     outputs=[result_box])

    refresh_btn.click(fn=load_ratings, outputs=[ratings_table])


if __name__ == "__main__":
    demo.launch(share=False,
                server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
                server_port=int(os.environ.get("GRADIO_SERVER_PORT", 7860)))
