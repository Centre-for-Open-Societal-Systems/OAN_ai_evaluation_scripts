from contextlib import asynccontextmanager
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# torchaudio 2.10+cu130 defaults to torchcodec; swap for a soundfile-backed loader.
import torchaudio
def _sf_load(uri, frame_offset=0, num_frames=-1, normalize=True,
             channels_first=True, format=None, backend=None, **kwargs):
    data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
    if frame_offset:
        data = data[frame_offset:]
    if num_frames > 0:
        data = data[:num_frames]
    t = torch.from_numpy(data.T if channels_first else data)
    return t, sr
torchaudio.load = _sf_load


CHECKPOINTS_DIR = Path(os.environ.get("CHECKPOINTS_DIR", "/checkpoints"))
REF_CACHE_DIR   = Path(os.environ.get("REF_CACHE_DIR", "/ref_cache"))
DIST_DIR        = Path(os.environ.get("DIST_DIR", "/app/dist"))
NFE_STEP        = int(os.environ.get("F5_NFE_STEP", "16"))
CACHE_SIZE      = int(os.environ.get("F5_CACHE_SIZE", "256"))

AMHARIC_MODELS = {"epoch_10", "epoch_5"}
DEFAULT_AMHARIC_MODEL = "epoch_10"

_f5_examples = None
def _find_f5_examples():
    global _f5_examples
    if _f5_examples is None:
        import f5_tts
        pkg_dir = Path(f5_tts.__spec__.submodule_search_locations[0])
        _f5_examples = pkg_dir / "infer" / "examples" / "basic"
    return _f5_examples


REFS = {
    "amharic": {
        "audio": str(REF_CACHE_DIR / "amharic_ref.wav"),
        "text":  (REF_CACHE_DIR / "amharic_ref.txt").read_text(encoding="utf-8").strip(),
    },
    "english": {
        "audio": None,
        "text":  "Some call me nature, others call me mother nature.",
    },
}


_models: dict = {}

def get_model(language: str, model: str):
    key = (language, model if language == "amharic" else "_base")
    m = _models.get(key)
    if m is not None:
        return m

    from f5_tts.api import F5TTS
    if language == "amharic":
        ckpt  = CHECKPOINTS_DIR / model / "model_last.pt"
        vocab = CHECKPOINTS_DIR / model / "vocab.txt"
        m = F5TTS(model="F5TTS_v1_Base", ckpt_file=str(ckpt), vocab_file=str(vocab))
    else:
        m = F5TTS(model="F5TTS_v1_Base")

    _models[key] = m
    return m


def _resolved_ref(language: str):
    ref = dict(REFS[language])
    if language == "english" and ref["audio"] is None:
        ref["audio"] = str(_find_f5_examples() / "basic_ref_en.wav")
    return ref


def _run_inference(language: str, model: str, text: str, nfe_step: int, speed: float) -> bytes:
    ref = _resolved_ref(language)
    f5 = get_model(language, model)
    audio_np, sr, _ = f5.infer(
        ref_file=ref["audio"],
        ref_text=ref["text"],
        gen_text=text,
        nfe_step=nfe_step,
        speed=speed,
    )
    arr = np.asarray(audio_np, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise RuntimeError("model produced non-finite audio (NaN/Inf)")

    buf = BytesIO()
    sf.write(buf, arr, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# MMS-TTS: vanilla facebook/mms-tts-amh + pedalboard polish (matches dinesh's bundle).
_mms_model = None
_mms_tokenizer = None
_mms_board = None
_mms_uroman = None

def _get_mms():
    global _mms_model, _mms_tokenizer, _mms_board, _mms_uroman
    if _mms_model is None:
        from transformers import VitsModel, VitsTokenizer
        from pedalboard import Pedalboard, PitchShift, Compressor, HighShelfFilter
        from uroman import Uroman
        _mms_uroman = Uroman()
        _mms_tokenizer = VitsTokenizer.from_pretrained("facebook/mms-tts-amh")
        m = VitsModel.from_pretrained("facebook/mms-tts-amh")
        # In recent transformers, noise scale is a model attribute, not a forward kwarg.
        m.noise_scale = 0.75
        m.speaking_rate = 1.05  # forward kwarg also accepted; setting attr keeps it consistent
        if torch.cuda.is_available():
            m = m.to("cuda")
        _mms_model = m.eval()
        _mms_board = Pedalboard([
            Compressor(threshold_db=-20, ratio=4),
            HighShelfFilter(cutoff_frequency_hz=3000, gain_db=3),
            PitchShift(semitones=-0.5),
        ])
    return _mms_model, _mms_tokenizer, _mms_board, _mms_uroman


def _run_mms(text: str) -> bytes:
    model, tok, board, ur = _get_mms()
    # facebook/mms-tts-amh expects romanized input; transformers' auto-uroman doesn't fire here.
    romanized = ur.romanize_string(text)
    inputs = tok(romanized, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    with torch.no_grad():
        wav = model(**inputs).waveform
    arr = wav.float().cpu().numpy().flatten()
    sr = model.config.sampling_rate
    arr = board(arr, sr).astype(np.float32)
    if not np.isfinite(arr).all():
        raise RuntimeError("MMS produced non-finite audio (NaN/Inf)")
    buf = BytesIO()
    sf.write(buf, arr, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# Cache on (engine, language, model, text, nfe_step, speed) — identical replays return instantly.
@lru_cache(maxsize=CACHE_SIZE)
def _cached_inference(engine: str, language: str, model: str, text: str, nfe_step: int, speed_milli: int) -> bytes:
    if engine == "mms":
        return _run_mms(text)
    return _run_inference(language, model, text, nfe_step, speed_milli / 1000.0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-warm: load every engine combo + run a tiny dummy inference
    # so the first real user request doesn't pay cold-start cost.
    warmup_combos = [
        ("f5",  "amharic", "epoch_10"),
        ("f5",  "amharic", "epoch_5"),
        ("f5",  "english", DEFAULT_AMHARIC_MODEL),  # model arg unused for English
        ("mms", "amharic", "_mms"),
    ]
    for eng, lang, mdl in warmup_combos:
        try:
            print(f"[warmup] loading {eng}/{lang}/{mdl} model...")
            if eng == "mms":
                _run_mms("ሰላም ለዓለም")
            else:
                get_model(lang, mdl)
                ref = _resolved_ref(lang)
                tiny_text = "ሰላም" if lang == "amharic" else "hello"
                get_model(lang, mdl).infer(
                    ref_file=ref["audio"],
                    ref_text=ref["text"],
                    gen_text=tiny_text,
                    nfe_step=8,
                    speed=1.0,
                )
            print(f"[warmup] {eng}/{lang}/{mdl} pre-warm complete")
        except Exception as e:
            print(f"[warmup] {eng}/{lang}/{mdl} pre-warm failed: {e}")
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SynthRequest(BaseModel):
    text: str
    language: str = "amharic"
    model: str = DEFAULT_AMHARIC_MODEL
    engine: str = "f5"  # "f5" | "mms"


@app.get("/health")
def health():
    return {
        "status": "ok",
        "engines": ["f5", "mms"],
        "languages": list(REFS.keys()),
        "amharic_models": sorted(AMHARIC_MODELS),
        "nfe_step": NFE_STEP,
    }


@app.post("/synthesize")
async def synthesize(req: SynthRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "text is required")

    if req.engine == "mms":
        try:
            wav_bytes = _cached_inference("mms", "amharic", "_mms", text, 0, 0)
        except Exception as e:
            raise HTTPException(500, str(e))
        return Response(content=wav_bytes, media_type="audio/wav")

    lang = req.language if req.language in REFS else "amharic"
    if lang == "amharic":
        if req.model not in AMHARIC_MODELS:
            raise HTTPException(400, f"unknown model {req.model!r}; allowed: {sorted(AMHARIC_MODELS)}")
        mdl = req.model
    else:
        mdl = DEFAULT_AMHARIC_MODEL  # ignored for English, but keeps cache key stable

    try:
        wav_bytes = _cached_inference("f5", lang, mdl, text, NFE_STEP, 1000)
    except Exception as e:
        raise HTTPException(500, str(e))

    return Response(content=wav_bytes, media_type="audio/wav")


app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="static")
