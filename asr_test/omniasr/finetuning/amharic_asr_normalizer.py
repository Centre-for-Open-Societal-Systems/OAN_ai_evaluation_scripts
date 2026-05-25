#!/usr/bin/env python3
"""
Minimal Amharic text normalizer for ASR training/evaluation.

Lighter than the TTS normalizer (`f5tts/ec2/amharic_tts_normalizer.py`):
ASR doesn't need to expand numerals to words — the acoustic model produces
characters and we want the reference text to match what a fluent transcriber
would write. The TTS normalizer is intentionally aggressive about converting
"3,200" → "ሦስት ሺ ሁለት መቶ" because TTS engines mispronounce numerals; for ASR
we keep numerals as-is so refs and predictions are scored on the same surface.

What this normalizer does:
  - Canonicalize Ethiopic homophones (ሃ ሐ ኃ → ሀ, etc.) so the model isn't
    penalized for picking a same-sounding-but-different glyph.
  - Strip extra whitespace, normalize Unicode (NFC).
  - Replace stray Latin period `.` with Amharic full stop `።`.
  - Drop control / zero-width characters.

What this normalizer does NOT do:
  - Expand numerals or currency.
  - Translate units.
  - Spell out abbreviations.
"""

import re
import unicodedata


# Homophone groups → canonical form. Ethiopic has multiple glyphs that
# represent the same sound; transcribers pick different glyphs inconsistently,
# so we collapse to one canonical glyph per row before scoring.
_HOMOPHONE_MAP = {
    # ha
    'ሃ': 'ሀ', 'ሐ': 'ሀ', 'ሓ': 'ሀ', 'ኀ': 'ሀ', 'ኃ': 'ሀ', 'ኻ': 'ሀ',
    # he
    'ሄ': 'ሁ', 'ሔ': 'ሁ',
    # se
    'ሠ': 'ሰ', 'ሡ': 'ሱ', 'ሢ': 'ሲ', 'ሣ': 'ሳ', 'ሤ': 'ሴ', 'ሥ': 'ስ', 'ሦ': 'ሶ',
    # 'a
    'ዐ': 'አ', 'ዑ': 'ኡ', 'ዒ': 'ኢ', 'ዓ': 'አ', 'ዔ': 'ኤ', 'ዕ': 'እ', 'ዖ': 'ኦ',
    # tse / s'a
    'ጸ': 'ፀ', 'ጹ': 'ፁ', 'ጺ': 'ፂ', 'ጻ': 'ፃ', 'ጼ': 'ፄ', 'ጽ': 'ፅ', 'ጾ': 'ፆ',
}

_ZW_RE = re.compile(r'[​-‏﻿]')   # zero-width / BOM
_WS_RE = re.compile(r'\s+')


def normalize_for_asr(text: str) -> str:
    """Canonicalize Amharic ASR reference / prediction text."""
    if not text:
        return ''

    # Unicode NFC — combine decomposed sequences
    text = unicodedata.normalize('NFC', text)

    # Strip zero-width / BOM characters
    text = _ZW_RE.sub('', text)

    # Canonicalize Ethiopic homophones
    text = ''.join(_HOMOPHONE_MAP.get(c, c) for c in text)

    # Latin period → Amharic full stop (matches Amharic prosody / typography)
    text = text.replace('.', '።')

    # Collapse whitespace
    text = _WS_RE.sub(' ', text).strip()

    return text


if __name__ == '__main__':
    import sys
    for line in sys.stdin:
        print(normalize_for_asr(line.rstrip('\n')))
