
"""
amharic_tts_normalizer.py
=========================
Amharic Text Normalization for TTS — Ethiopia OpenAgriNet (OAN)
Agricultural Information Service

PURPOSE
-------
Converts raw agricultural data text (numbers, prices, yields, units,
dates, percentages, ranges) into fully spelled-out Amharic words before
passing to any TTS engine (Piper, IMS-Toucan, MMS).

Neither espeak-ng nor neural TTS models can reliably pronounce Arabic
numerals, currency symbols, or unit abbreviations in Amharic. This
module resolves all non-standard words to their spoken Amharic forms
BEFORE the text reaches the synthesizer.

USAGE
-----
    from amharic_tts_normalizer import normalize_for_tts

    raw   = "የስንዴ ዋጋ 3,200 ብር/ኩንታል ነው። ምርት 25 ኩ/ሄ ደርሷል።"
    clean = normalize_for_tts(raw)
    # → "የስንዴ ዋጋ ሦስት ሺ ሁለት መቶ ብር በኩንታል ነው። ምርት ሃያ አምስት ኩንታል በሄክታር ደርሷል።"

    audio = piper_tts.synthesize(clean)

INTEGRATION POINTS
------------------
  FastAPI + Pipecat pipeline:
    Place normalize_for_tts() as the last step in your RAG response
    processor, before the text is passed to the Pipecat TTS service frame.

  Piper (recommended for Amharic):
    tts_text = normalize_for_tts(rag_response)
    # pass tts_text directly to PiperTTSService

  IMS-Toucan:
    Same — normalize first, then call ToucanTTSInterface.read_to_file()

  Kokoro-82M (recommended for naturalness):
    Kokoro uses eSpeak-NG internally to convert text → IPA phonemes before
    synthesis. Without normalization, eSpeak-NG receives raw Arabic numerals,
    currency symbols, and unit abbreviations that it cannot reliably convert
    to Amharic IPA — producing mispronounced or silent output.
    This module resolves all such tokens to clean Amharic words BEFORE
    eSpeak-NG sees them, making Kokoro produce correct pronunciation.

    Usage (no changes to this module required):

        from kokoro import KPipeline
        from amharic_tts_normalizer import normalize_for_tts

        pipeline = KPipeline(lang_code='am')   # Amharic lang code
        raw  = "የስንዴ ዋጋ 3,200 ብር/ኩንታል ነው።"
        clean = normalize_for_tts(raw)
        # → "የስንዴ ዋጋ ሦስት ሺ ሁለት መቶ ብር በኩንታል ነው።"
        for _, _, audio in pipeline(clean, voice='am_your_voice'):
            sf.write('output.wav', audio, 24000)

    What this normalizer fixes for Kokoro:
      - Arabic numerals     3,200      → ሦስት ሺ ሁለት መቶ
      - Currency            1,250 ብር  → አንድ ሺ ሁለት መቶ ሃምሳ ብር
      - Agricultural units  25 ኩ/ሄ   → ሃያ አምስት ኩንታል በሄክታር
      - Ranges              18-22°C   → ከአስራ ስምንት እስከ ሃያ ሁለት ዲግሪ ሴልሺዮስ
      - Percentages         35%       → ሠላሳ አምስት ፐርሰንት
      - Ethiopian dates     ሚያዚያ 15  → ሚያዚያ አስራ አምስት
      - Amharic homophones  ሃ ሐ ኃ    → canonical ሀ (consistent IPA)
      - Abbreviations       MoA       → የግብርና ሚኒስቴር
      - Latin punctuation   . ,       → ። ፣  (correct prosody breaks)
      - Stray symbols       * # =     → stripped

PIPELINE POSITION
-----------------
  RAG answer (raw)
      │
      ▼
  normalize_for_tts()   ← THIS MODULE
      │
      ▼
  TTS engine (Piper / Toucan)
      │
      ▼
  FFmpeg: resample → 8kHz mono G.711 A-law
      │
      ▼
  Pipecat telephony adapter → PSTN/VoIP

TESTING
-------
  Run this file directly to execute built-in test cases:
      python amharic_tts_normalizer.py

DEPENDENCIES
------------
  Python 3.8+, standard library only (re, unicodedata). No third-party
  packages required.

LIMITATIONS & KNOWN GAPS
------------------------
  - Ethiopian calendar date conversion from Gregorian is NOT included.
    Dates received from ATI/MoA data feeds are assumed to already be in
    EC format (e.g., "ሚያዚያ 15 2016"). Add a Gregorian→EC converter
    upstream if your data source uses Gregorian dates.
  - Very large numbers (billions+) are not common in agricultural data
    and are left as-is for now; add if needed.
  - Amharic has regional pronunciation variation (e.g., ሠላሳ vs ሶሳ for 30).
    This module uses the standard Addis Ababa / formal broadcast form.
  - Context-sensitive disambiguation (e.g., "25" in a date vs. a price)
    relies on ordering of regex rules. The most specific pattern wins.
    If you encounter mismatches in production, add more specific patterns
    to CONTEXT_PATTERNS before the generic number rules.
"""

import re
import unicodedata
from typing import Optional


# ─────────────────────────────────────────────
# SECTION 1: NUMBER VOCABULARY
# ─────────────────────────────────────────────

# Units 0–9
_ONES = [
    "ዜሮ",    # 0
    "አንድ",   # 1
    "ሁለት",   # 2
    "ሦስት",   # 3
    "አራት",   # 4
    "አምስት",  # 5
    "ስድስት",  # 6
    "ሰባት",   # 7
    "ስምንት",  # 8
    "ዘጠኝ",   # 9
]

# Teens 11–19 (አስራ + unit)
_TEENS = [
    "አስር",          # 10
    "አስራ አንድ",     # 11
    "አስራ ሁለት",     # 12
    "አስራ ሦስት",     # 13
    "አስራ አራት",     # 14
    "አስራ አምስት",    # 15
    "አስራ ስድስት",    # 16
    "አስራ ሰባት",     # 17
    "አስራ ስምንት",    # 18
    "አስራ ዘጠኝ",     # 19
]

# Tens 20–90
_TENS = [
    "",          # placeholder for 0
    "",          # placeholder for 10 (handled by _TEENS)
    "ሃያ",        # 20
    "ሠላሳ",       # 30
    "አርባ",       # 40
    "ሃምሳ",       # 50
    "ስልሳ",       # 60
    "ሰባ",        # 70
    "ሰማንያ",      # 80
    "ዘጠና",       # 90
]


def _int_to_amharic(n: int) -> str:
    """
    Convert a non-negative integer to its Amharic spoken word form.

    Handles 0 – 999,999,999.

    Examples:
        _int_to_amharic(0)       → "ዜሮ"
        _int_to_amharic(15)      → "አስራ አምስት"
        _int_to_amharic(100)     → "አንድ መቶ"
        _int_to_amharic(1200)    → "አንድ ሺ ሁለት መቶ"
        _int_to_amharic(3200)    → "ሦስት ሺ ሁለት መቶ"
        _int_to_amharic(14700)   → "አስራ አራት ሺ ሰባት መቶ"
        _int_to_amharic(250000)  → "ሁለት መቶ ሃምሳ ሺ"
        _int_to_amharic(1000000) → "አንድ ሚሊዮን"
    """
    if n < 0:
        return "ሚነስ " + _int_to_amharic(-n)

    if n == 0:
        return _ONES[0]

    parts = []

    # Millions
    if n >= 1_000_000:
        millions = n // 1_000_000
        parts.append(_int_to_amharic(millions) + " ሚሊዮን")
        n %= 1_000_000

    # Hundred-thousands and thousands
    if n >= 1_000:
        thousands = n // 1_000
        parts.append(_int_to_amharic(thousands) + " ሺ")
        n %= 1_000

    # Hundreds
    if n >= 100:
        hundreds = n // 100
        # "አንድ መቶ" not just "መቶ" — always prefix the multiplier
        parts.append(_ONES[hundreds] + " መቶ")
        n %= 100

    # Tens and units
    if n > 0:
        if n < 10:
            parts.append(_ONES[n])
        elif n < 20:
            parts.append(_TEENS[n - 10])
        else:
            tens = _TENS[n // 10]
            unit = n % 10
            if unit == 0:
                parts.append(tens)
            else:
                parts.append(tens + " " + _ONES[unit])

    return " ".join(parts)


def _decimal_to_amharic(integer_part: int, decimal_str: str) -> str:
    """
    Convert a decimal number to Amharic spoken form.
    The fractional part is read digit-by-digit after "ነጥብ" (netib = point).

    Examples:
        _decimal_to_amharic(3, "5")   → "ሦስት ነጥብ አምስት"
        _decimal_to_amharic(2, "75")  → "ሁለት ነጥብ ሰባት አምስት"
        _decimal_to_amharic(0, "8")   → "ዜሮ ነጥብ ስምንት"
        _decimal_to_amharic(14, "3")  → "አስራ አራት ነጥብ ሦስት"
    """
    int_words = _int_to_amharic(integer_part)
    digit_words = " ".join(_ONES[int(d)] for d in decimal_str if d.isdigit())
    return f"{int_words} ነጥብ {digit_words}"


# ─────────────────────────────────────────────
# SECTION 2: UNIT AND ABBREVIATION VOCABULARY
# ─────────────────────────────────────────────

# Agricultural units: (pattern, replacement_template)
# {N} will be replaced by the normalized number
# Order matters — more specific patterns first

UNIT_PATTERNS = [
    # Yield expressions — number + unit/unit (must come before bare units)
    # qt/ha, ኩ/ሄ, quintal/hectare variants
    (r"(\d[\d,\.]*)\s*(?:ኩ[\.\/]ሄ|qt[\/]ha|ql[\/]ha|quintal[s]?\s*/\s*ha)",
     lambda m: _int_to_amharic(_clean_int(m.group(1))) + " ኩንታል በሄክታር"),

    # t/ha, ton/hectare
    (r"(\d[\d,\.]*)\s*(?:t[\/]ha|ቶን[\/]ሄ|ton[s]?\s*/\s*ha)",
     lambda m: _expand_number_unit(m.group(1), "ቶን በሄክታር")),

    # kg/ha
    (r"(\d[\d,\.]*)\s*(?:kg[\/]ha|ኪሎ[\/]ሄ|kilogram[s]?\s*/\s*ha)",
     lambda m: _expand_number_unit(m.group(1), "ኪሎ ግራም በሄክታር")),

    # Price per quintal: ብር/ኩንታል or /ኩ or /quintal
    (r"(\d[\d,\.]*)\s*ብር\s*[\/]\s*(?:ኩንታል|ኩ|quintal)",
     lambda m: _expand_number_unit(m.group(1), "ብር በኩንታል")),

    # Price per kg: ብር/ኪሎ
    (r"(\d[\d,\.]*)\s*ብር\s*[\/]\s*(?:ኪሎ|kg|kilo)",
     lambda m: _expand_number_unit(m.group(1), "ብር በኪሎ")),

    # Rainfall: mm
    (r"(\d[\d,\.]*)\s*mm\b",
     lambda m: _expand_number_unit(m.group(1), "ሚሊሜትር")),

    # Temperature: °C or degrees C
    (r"(\d[\d,\.]*)\s*°C\b",
     lambda m: _expand_number_unit(m.group(1), "ዲግሪ ሴልሺዮስ")),

    # Hectare standalone
    (r"(\d[\d,\.]*)\s*(?:ሄክታር|ha\b|hectare[s]?)",
     lambda m: _expand_number_unit(m.group(1), "ሄክታር")),

    # Quintal standalone
    (r"(\d[\d,\.]*)\s*(?:ኩንታል|qt\b|quintal[s]?)",
     lambda m: _expand_number_unit(m.group(1), "ኩንታል")),

    # Kilogram standalone
    (r"(\d[\d,\.]*)\s*(?:ኪሎ\s*ግራም|kilogram[s]?|kg\b)",
     lambda m: _expand_number_unit(m.group(1), "ኪሎ ግራም")),

    # Kilo standalone
    (r"(\d[\d,\.]*)\s*(?:ኪሎ|kilo\b)",
     lambda m: _expand_number_unit(m.group(1), "ኪሎ")),

    # Tonne / ton standalone
    (r"(\d[\d,\.]*)\s*(?:ቶን|tonne[s]?|ton[s]?\b)",
     lambda m: _expand_number_unit(m.group(1), "ቶን")),

    # Gram
    (r"(\d[\d,\.]*)\s*(?:ግራም|gram[s]?|g\b)",
     lambda m: _expand_number_unit(m.group(1), "ግራም")),

    # Liter
    (r"(\d[\d,\.]*)\s*(?:ሊትር|litre[s]?|liter[s]?|L\b|l\b)",
     lambda m: _expand_number_unit(m.group(1), "ሊትር")),

    # Meter
    (r"(\d[\d,\.]*)\s*(?:ሜትር|meter[s]?|metre[s]?|m\b)",
     lambda m: _expand_number_unit(m.group(1), "ሜትር")),
]


def _clean_int(s: str) -> int:
    """Strip commas and convert to int. '3,200' → 3200"""
    return int(s.replace(",", "").replace(".", ""))


def _expand_number_unit(num_str: str, unit_amharic: str) -> str:
    """
    Expand a number string (possibly decimal or with commas) followed by
    an Amharic unit string.

    '3,200' + 'ብር' → 'ሦስት ሺ ሁለት መቶ ብር'
    '25.5'  + 'ኩንታል' → 'ሃያ አምስት ነጥብ አምስት ኩንታል'
    """
    num_str = num_str.replace(",", "")
    if "." in num_str:
        int_part, dec_part = num_str.split(".", 1)
        number_words = _decimal_to_amharic(int(int_part), dec_part)
    else:
        number_words = _int_to_amharic(int(num_str))
    return f"{number_words} {unit_amharic}"


# ─────────────────────────────────────────────
# SECTION 3: CURRENCY NORMALIZATION
# ─────────────────────────────────────────────

def _normalize_currency(text: str) -> str:
    """
    Convert currency expressions to spoken Amharic.

    Handles:
      - ብር prefix/suffix (Ethiopian birr)
      - ETB, Br abbreviations
      - Decimal birr amounts (birr and santim)

    Examples:
      '3,200 ብር'  → 'ሦስት ሺ ሁለት መቶ ብር'
      'ETB 450'   → 'አራት መቶ ሃምሳ ብር'
      '1,250.50 ብር' → 'አንድ ሺ ሁለት መቶ ሃምሳ ብር እና ሃምሳ ሳንቲም'
    """
    # Pattern: number (with optional commas/decimal) followed by ብር
    def replace_birr_suffix(m):
        num = m.group(1).replace(",", "")
        if "." in num:
            birr_str, santim_str = num.split(".", 1)
            santim_int = round(float("0." + santim_str) * 100)
            result = _int_to_amharic(int(birr_str)) + " ብር"
            if santim_int > 0:
                result += " እና " + _int_to_amharic(santim_int) + " ሳንቲም"
            return result
        else:
            return _int_to_amharic(int(num)) + " ብር"

    # "3,200 ብር" or "3200ብር"
    # Negative lookahead: do NOT match when ብር is followed by / (price-per-unit,
    # handled by UNIT_PATTERNS) e.g. "3,200 ብር/ኩንታል" must not be consumed here.
    text = re.sub(
        r"(\d[\d,]*(?:\.\d+)?)\s*ብር(?!\s*[\/])",
        replace_birr_suffix,
        text
    )

    # "ETB 450" or "Br 450" or "ETB450"
    def replace_birr_prefix(m):
        num = m.group(2).replace(",", "")
        if "." in num:
            birr_str, santim_str = num.split(".", 1)
            santim_int = round(float("0." + santim_str) * 100)
            result = _int_to_amharic(int(birr_str)) + " ብር"
            if santim_int > 0:
                result += " እና " + _int_to_amharic(santim_int) + " ሳንቲም"
            return result
        else:
            return _int_to_amharic(int(num)) + " ብር"

    text = re.sub(
        r"\b(ETB|Br|BR)\s*(\d[\d,]*(?:\.\d+)?)",
        replace_birr_prefix,
        text
    )

    return text


# ─────────────────────────────────────────────
# SECTION 4: PERCENTAGE NORMALIZATION
# ─────────────────────────────────────────────

def _normalize_percentages(text: str) -> str:
    """
    Convert percentage expressions to spoken Amharic.

    Uses "ፐርሰንት" (persent) — the borrowed term widely understood
    in both urban and rural Ethiopia.

    Examples:
      '18%'   → 'አስራ ስምንት ፐርሰንት'
      '4.5%'  → 'አራት ነጥብ አምስት ፐርሰንት'
      '100%'  → 'አንድ መቶ ፐርሰንት'
    """
    def replace_percent(m):
        num = m.group(1).replace(",", "")
        if "." in num:
            int_part, dec_part = num.split(".", 1)
            return _decimal_to_amharic(int(int_part), dec_part) + " ፐርሰንት"
        else:
            return _int_to_amharic(int(num)) + " ፐርሰንት"

    # Handles "18%", "18 %", "18 percent", "18 pct"
    # Note: \b after % fails because % is not a word character — use lookahead instead
    text = re.sub(
        r"(\d[\d,]*(?:\.\d+)?)\s*(?:%|ፐርሰንት|percent|pct)(?![A-Za-z\d])",
        replace_percent,
        text,
        flags=re.IGNORECASE
    )
    return text


# ─────────────────────────────────────────────
# SECTION 5: RANGE NORMALIZATION
# ─────────────────────────────────────────────

def _normalize_ranges(text: str) -> str:
    """
    Convert numeric ranges to Amharic using ከ...እስከ (ke...eske = from...to).

    Handles ranges before unit abbreviations are expanded.

    Examples:
      '20-25 ኩ/ሄ'  → 'ከሃያ እስከ ሃያ አምስት ኩንታል በሄክታር'
      '15-20°C'    → 'ከአስራ አምስት እስከ ሃያ ዲግሪ ሴልሺዮስ'
      '500-700 ብር' → 'ከአምስት መቶ እስከ ሰባት መቶ ብር'
      '2.5-3.0 t/ha' → 'ከሁለት ነጥብ አምስት እስከ ሦስት ቶን በሄክታር'
    """
    # Range with unit: "20-25 ኩ/ሄ" — capture numbers and the full unit fragment
    # We do a first pass to restructure ranges; unit expansion happens afterwards
    def replace_range(m):
        n1 = m.group(1).replace(",", "")
        n2 = m.group(2).replace(",", "")
        unit_frag = m.group(3) if m.group(3) else ""

        def num_words(s):
            if "." in s:
                int_p, dec_p = s.split(".", 1)
                return _decimal_to_amharic(int(int_p), dec_p)
            return _int_to_amharic(int(s))

        prefix = f"ከ{num_words(n1)} እስከ {num_words(n2)}"
        if unit_frag.strip():
            return prefix + " " + unit_frag.strip()
        return prefix

    # Pattern: number[-–]number optionally followed by non-digit unit chars
    text = re.sub(
        r"(\d[\d,]*(?:\.\d+)?)[-–](\d[\d,]*(?:\.\d+)?)"
        r"\s*([^\d\s።፣፤\n][^\s።፣፤\n]*)?",
        replace_range,
        text
    )
    return text


# ─────────────────────────────────────────────
# SECTION 6: DATE NORMALIZATION
# ─────────────────────────────────────────────

# Ethiopian calendar months in order
_ETHIO_MONTHS = {
    "መስከረም": 1, "ጥቅምት": 2, "ህዳር": 3, "ታህሳስ": 4,
    "ጥር": 5, "የካቲት": 6, "መጋቢት": 7, "ሚያዚያ": 8,
    "ግንቦት": 9, "ሰኔ": 10, "ሐምሌ": 11, "ነሐሴ": 12, "ጳጉሜ": 13,
}

_ETHIO_MONTH_LIST = list(_ETHIO_MONTHS.keys())


def _normalize_dates(text: str) -> str:
    """
    Normalize Ethiopian calendar dates to spoken Amharic.

    Expects dates already in EC format. Gregorian→EC conversion
    must happen upstream (not in scope here).

    Pattern: <MonthName> <day> <year>
    Example: 'ሚያዚያ 15 2016' → 'ሚያዚያ አስራ አምስት ሁለት ሺ አስራ ስድስት'

    Also handles:
      'ሚያዚያ/15/2016' and 'ሚያዚያ-15-2016'
    """
    month_pattern = "|".join(re.escape(m) for m in _ETHIO_MONTH_LIST)

    def replace_date(m):
        month = m.group(1)
        day = int(m.group(2))
        year = int(m.group(3))
        return f"{month} {_int_to_amharic(day)} {_int_to_amharic(year)}"

    text = re.sub(
        rf"({month_pattern})\s*[\/\-\s]\s*(\d{{1,2}})\s*[\/\-\s]\s*(\d{{4}})",
        replace_date,
        text
    )
    return text


# ─────────────────────────────────────────────
# SECTION 7: ABBREVIATION EXPANSION
# ─────────────────────────────────────────────

# OAN-specific abbreviations common in agricultural data
# Ordered from most specific to most general
ABBREVIATION_MAP = {
    # Yield units
    "ኩ/ሄ":   "ኩንታል በሄክታር",
    "qt/ha":  "ኩንታል በሄክታር",
    "ql/ha":  "ኩንታል በሄክታር",
    "t/ha":   "ቶን በሄክታር",
    "kg/ha":  "ኪሎ ግራም በሄክታር",
    "g/ha":   "ግራም በሄክታር",

    # Unit symbols
    "ሄ":      "ሄክታር",
    "ኩ":      "ኩንታል",

    # Organization abbreviations relevant to OAN domain
    "MoA":    "የግብርና ሚኒስቴር",
    "ATI":    "ኤቲአይ",
    "COSS":   "ኮስ",

    # Common data abbreviations
    "N/A":    "መረጃ የለም",
    "n/a":    "መረጃ የለም",
    "TBD":    "በቅርቡ ይታወቃል",
    "Est.":   "ግምት",
    "est.":   "ግምት",
    "avg.":   "አማካይ",
    "Avg.":   "አማካይ",
    "max.":   "ከፍተኛ",
    "min.":   "ዝቅተኛ",
    "no.":    "ቁጥር",
    "No.":    "ቁጥር",
    "Fig.":   "ምሥዕል",
    "vs.":    "እና",
}


def _expand_abbreviations(text: str) -> str:
    """
    Expand known abbreviations to full Amharic words.
    Longer/more specific abbreviations are expanded first to avoid
    partial matches.
    """
    # Sort by length descending so longer patterns match first
    for abbr, expansion in sorted(
        ABBREVIATION_MAP.items(), key=lambda x: -len(x[0])
    ):
        # Word-boundary aware replacement
        text = re.sub(
            r"(?<![ሀ-ፐA-Za-z])" + re.escape(abbr) + r"(?![ሀ-ፐA-Za-z])",
            expansion,
            text
        )
    return text


# ─────────────────────────────────────────────
# SECTION 8: BARE NUMBER NORMALIZATION
# ─────────────────────────────────────────────

def _normalize_bare_numbers(text: str) -> str:
    """
    Expand any remaining Arabic numerals not caught by earlier passes.

    Handles:
      - Plain integers: '25', '1,200'
      - Decimals: '3.5', '14.25'

    This runs LAST so it only catches numbers not already handled
    by currency, unit, percentage, or range rules.
    """
    def replace_number(m):
        num = m.group(0).replace(",", "")
        if "." in num:
            int_part, dec_part = num.split(".", 1)
            return _decimal_to_amharic(int(int_part), dec_part)
        else:
            return _int_to_amharic(int(num))

    # Match numbers with optional comma-separators and optional decimal
    text = re.sub(r"\d[\d,]*(?:\.\d+)?", replace_number, text)
    return text


# ─────────────────────────────────────────────
# SECTION 9: UNIT PATTERN APPLICATION
# ─────────────────────────────────────────────

def _apply_unit_patterns(text: str) -> str:
    """
    Apply agricultural unit patterns in order of specificity.
    Each pattern expands number + unit into full Amharic words.
    """
    for pattern, replacement_fn in UNIT_PATTERNS:
        text = re.sub(pattern, replacement_fn, text, flags=re.IGNORECASE)
    return text


# ─────────────────────────────────────────────
# SECTION 10: CHARACTER NORMALIZATION
# ─────────────────────────────────────────────

# Amharic has several homophone character groups that should be
# canonicalized before TTS to avoid inconsistent phonemization.
_CHAR_EQUIVALENTS = {
    # ha group: ሀ ሃ ሐ ሓ ኀ ኃ → canonical ሀ
    "ሃ": "ሀ", "ሐ": "ሀ", "ሓ": "ሀ", "ኀ": "ሀ", "ኃ": "ሀ",
    # sa group: ሰ ሠ → ሰ
    "ሠ": "ሰ",
    # tsa group: ጸ ፀ → ጸ
    "ፀ": "ጸ",
    # a group: አ ዓ → አ
    "ዓ": "አ",
    # wa group: ው ዉ → ው
    "ዉ": "ው",
}


def _normalize_amharic_chars(text: str) -> str:
    """
    Canonicalize Amharic homophone characters to their standard forms.
    This prevents the TTS phonemizer from receiving ambiguous input.
    """
    for variant, canonical in _CHAR_EQUIVALENTS.items():
        text = text.replace(variant, canonical)
    return text


# ─────────────────────────────────────────────
# SECTION 11: PUNCTUATION NORMALIZATION
# ─────────────────────────────────────────────

def _normalize_punctuation(text: str) -> str:
    """
    Ensure Amharic punctuation is used correctly for TTS prosody.

    - Latin period (.) → Amharic full stop (።) at sentence ends
    - Latin comma (,) inside Amharic text → Amharic comma (፣)
    - Preserve commas inside numbers (handled before this step)
    - Remove symbols that have no spoken equivalent: *, #, |, =
    """
    # Replace standalone Latin periods (not inside numbers — those are
    # already expanded by this point) with Amharic full stop
    text = re.sub(r"(?<![0-9])\.(?![0-9])", "።", text)

    # Replace Latin commas between Amharic words with Amharic comma
    # (commas inside numbers are already gone at this point)
    text = re.sub(r",", "፣", text)

    # Remove symbols with no spoken form
    text = re.sub(r"[*#|=<>~^`\\]", " ", text)

    # Collapse multiple spaces
    text = re.sub(r"  +", " ", text)

    return text.strip()


# ─────────────────────────────────────────────
# SECTION 12: MAIN NORMALIZER
# ─────────────────────────────────────────────

def normalize_for_tts(text: str) -> str:
    """
    Main entry point. Convert raw Amharic agricultural text (containing
    numbers, prices, yields, units, dates, percentages) to fully
    spelled-out Amharic words ready for TTS synthesis.

    Processing order (IMPORTANT — do not reorder without testing):
      1. Character normalization  — homophone canonical forms
      2. Abbreviation expansion   — ኩ/ሄ → ኩንታል በሄክታር etc.
      3. Date normalization        — EC calendar dates
      4. Range normalization       — 20-25 → ከሃያ እስከ ሃያ አምስት
      5. Currency normalization    — ብር / ETB / Br
      6. Percentage normalization  — % / percent
      7. Unit pattern application  — number + agricultural unit
      8. Bare number expansion     — any remaining Arabic numerals
      9. Punctuation normalization — Latin → Amharic punctuation

    Args:
        text: Raw Amharic text string, possibly containing numbers,
              abbreviations, currency, and unit symbols.

    Returns:
        Normalized Amharic string with all non-standard words expanded
        to their spoken forms. Safe to pass directly to any TTS engine.

    Example:
        >>> normalize_for_tts("የስንዴ ዋጋ 3,200 ብር/ኩንታል ነው። ምርት 25 ኩ/ሄ ደርሷል።")
        'የስንዴ ዋጋ ሦስት ሺ ሁለት መቶ ብር በኩንታል ነው። ምርት ሃያ አምስት ኩንታል በሄክታር ደርሷል።'

        >>> normalize_for_tts("የዝናብ መጠን 450mm ሆኗል፣ ሙቀት 18-22°C ነው።")
        'የዝናብ መጠን አራት መቶ ሃምሳ ሚሊሜትር ሆኗል፣ ሙቀት ከአስራ ስምንት እስከ ሃያ ሁለት ዲግሪ ሴልሺዮስ ነው።'
    """
    # Step 1: Canonical character forms
    text = _normalize_amharic_chars(text)

    # Step 2: Expand abbreviations (before numbers so ኩ/ሄ is caught first)
    text = _expand_abbreviations(text)

    # Step 3: Dates (before range normalization to avoid date digit confusion)
    text = _normalize_dates(text)

    # Step 4: Ranges (before currency/units so "500-700 ብር" is handled whole)
    text = _normalize_ranges(text)

    # Step 5: Currency
    text = _normalize_currency(text)

    # Step 6: Percentages
    text = _normalize_percentages(text)

    # Step 7: Unit patterns (number + agricultural unit combos)
    text = _apply_unit_patterns(text)

    # Step 8: Any remaining bare Arabic numerals
    text = _normalize_bare_numbers(text)

    # Step 9: Punctuation cleanup
    text = _normalize_punctuation(text)

    return text


# ─────────────────────────────────────────────
# SECTION 13: CONVENIENCE WRAPPERS
# ─────────────────────────────────────────────

def number_to_amharic(n: int) -> str:
    """
    Public helper: convert an integer to Amharic words.
    Useful for injecting normalized numbers into template strings
    before calling normalize_for_tts().

    Example:
        >>> number_to_amharic(3200)
        'ሦስት ሺ ሁለት መቶ'
    """
    return _int_to_amharic(n)


def price_to_amharic(amount: float, unit: Optional[str] = None) -> str:
    """
    Public helper: convert a price to Amharic words with optional per-unit.

    Args:
        amount: Price in birr (float).
        unit:   Optional unit string in Amharic, e.g. 'ኩንታል', 'ኪሎ'.
                If provided, output will be "[amount] ብር በ[unit]".

    Examples:
        >>> price_to_amharic(3200)
        'ሦስት ሺ ሁለት መቶ ብር'
        >>> price_to_amharic(3200, 'ኩንታል')
        'ሦስት ሺ ሁለት መቶ ብር በኩንታል'
        >>> price_to_amharic(32.50, 'ኪሎ')
        'ሠላሳ ሁለት ነጥብ አምስት ብር በኪሎ'
    """
    birr = int(amount)
    santim = round((amount - birr) * 100)
    result = _int_to_amharic(birr) + " ብር"
    if santim > 0:
        result += " እና " + _int_to_amharic(santim) + " ሳንቲም"
    if unit:
        result += " በ" + unit
    return result


def yield_to_amharic(value: float, unit: str = "ኩንታል በሄክታር") -> str:
    """
    Public helper: convert a yield value to Amharic words.

    Args:
        value: Numeric yield value (float).
        unit:  Amharic unit string. Defaults to "ኩንታል በሄክታር".

    Examples:
        >>> yield_to_amharic(25)
        'ሃያ አምስት ኩንታል በሄክታር'
        >>> yield_to_amharic(3.5, 'ቶን በሄክታር')
        'ሦስት ነጥብ አምስት ቶን በሄክታር'
    """
    return _expand_number_unit(str(value), unit)


# ─────────────────────────────────────────────
# SECTION 14: TEST SUITE
# ─────────────────────────────────────────────

def _run_tests():
    """
    Built-in test cases. Run with: python amharic_tts_normalizer.py

    If all tests pass, the module is working correctly.
    Failed tests print the input, expected, and actual output.
    """
    test_cases = [
        # ── Numbers ──────────────────────────────────────────────────────────
        ("0",               "ዜሮ"),
        ("1",               "አንድ"),
        ("15",              "አስራ አምስት"),
        ("100",             "አንድ መቶ"),
        ("250",             "ሁለት መቶ ሃምሳ"),
        ("1,000",           "አንድ ሺ"),
        ("3,200",           "ሦስት ሺ ሁለት መቶ"),
        ("14,700",          "አስራ አራት ሺ ሰባት መቶ"),
        ("250,000",         "ሁለት መቶ ሃምሳ ሺ"),
        ("1,000,000",       "አንድ ሚሊዮን"),

        # ── Currency ──────────────────────────────────────────────────────────
        ("3,200 ብር",        "ሦስት ሺ ሁለት መቶ ብር"),
        ("ETB 450",         "አራት መቶ ሃምሳ ብር"),
        ("Br 600",          "ስድስት መቶ ብር"),
        ("1,200.50 ብር",     "አንድ ሺ ሁለት መቶ ብር እና ሃምሳ ሳንቲም"),

        # ── Prices per unit ───────────────────────────────────────────────────
        ("3,200 ብር/ኩንታል",  "ሦስት ሺ ሁለት መቶ ብር በኩንታል"),
        ("32 ብር/ኪሎ",       "ሠላሳ ሁለት ብር በኪሎ"),

        # ── Yields ────────────────────────────────────────────────────────────
        ("25 ኩ/ሄ",          "ሃያ አምስት ኩንታል በሄክታር"),
        ("25 qt/ha",        "ሃያ አምስት ኩንታል በሄክታር"),
        ("3.5 t/ha",        "ሦስት ነጥብ አምስት ቶን በሄክታር"),
        ("2,400 kg/ha",     "ሁለት ሺ አራት መቶ ኪሎ ግራም በሄክታር"),

        # ── Rainfall and temperature ──────────────────────────────────────────
        ("450mm",           "አራት መቶ ሃምሳ ሚሊሜትር"),
        ("22°C",            "ሃያ ሁለት ዲግሪ ሴልሺዮስ"),

        # ── Percentages ───────────────────────────────────────────────────────
        ("18%",             "አስራ ስምንት ፐርሰንት"),
        ("4.5%",            "አራት ነጥብ አምስት ፐርሰንት"),

        # ── Ranges ────────────────────────────────────────────────────────────
        ("20-25 ኩ/ሄ",       "ከሃያ እስከ ሃያ አምስት ኩንታል በሄክታር"),
        ("500-700 ብር",      "ከአምስት መቶ እስከ ሰባት መቶ ብር"),

        # ── Full sentences ────────────────────────────────────────────────────
        (
            "የስንዴ ዋጋ 3,200 ብር/ኩንታል ነው።",
            "የስንዴ ዋጋ ሦስት ሺ ሁለት መቶ ብር በኩንታል ነው።"
        ),
        (
            "ምርት 25 ኩ/ሄ ደርሷል።",
            "ምርት ሃያ አምስት ኩንታል በሄክታር ደርሷል።"
        ),
    ]

    passed = 0
    failed = 0

    for i, (input_text, expected) in enumerate(test_cases):
        result = normalize_for_tts(input_text)
        if result == expected:
            passed += 1
        else:
            failed += 1
            print(f"\n  FAIL [test {i+1}]")
            print(f"    Input:    {input_text!r}")
            print(f"    Expected: {expected!r}")
            print(f"    Got:      {result!r}")

    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed out of {len(test_cases)} tests")
    if failed == 0:
        print("All tests passed ✓")
    print("="*50)
    return failed == 0


if __name__ == "__main__":
    _run_tests()
