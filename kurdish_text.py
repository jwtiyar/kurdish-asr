"""Shared Sorani Kurdish Unicode normalization, data filtering, and dev-term cleanup.

Strict Sorani Unicode conventions used for dictation output and cleaned training labels:
  - ھ (U+06BE): consonant /h/ (always two-eyed, never confused with ە)
  - ە (U+06D5): vowel /æ/ (non-joining on the left)
  - ه (U+0647): resolved by position (word-initial / pre-vowel -> ھ, word-final -> ە)

For WER/CER evaluation against raw Common Voice 28 labels, `normalize_for_eval`
folds ھ -> ه so ھەموو and هەموو are scored as equivalent.
"""

import re

# Safe post-processing for phonetic Sorani renderings of common dev terms.
# Edit freely; only exact word/phrase matches are replaced.
TECH_TERM_REPLACEMENTS = {
    "ئەی پی ئای": "API",
    "ئەیپی ئایی": "API",
    "ئەیپی ئای": "API",
    "ئەپی ئای": "API",
    "کۆمیت": "commit",
    "کۆمێت": "commit",
    "کۆمید": "commit",
    "پرۆمپت": "prompt",
    "پڕۆمپت": "prompt",
    "مۆدێل": "model",
    "چات": "chat",
    "کۆد": "code",
    "فایل": "file",
    "سکریپت": "script",
    "سکڕیپت": "script",
}

_TECH_TERM_PATTERN = re.compile(
    "(?<!\\w)("
    + "|".join(
        re.escape(k)
        for k in sorted(TECH_TERM_REPLACEMENTS, key=len, reverse=True)
    )
    + ")(?!\\w)"
)

# Standalone Sorani particles that are never valid with consonant ه (U+0647);
# seeing them indicates an Arabic-keyboard transcription (should be بە / لە / کە).
_ARABIC_KB_PARTICLES = frozenset({"به", "له", "که"})
_EDGE_PUNCT = ".,!?;:،؛؟\"'()[]{}«»"

_WORD_INITIAL_HEH = re.compile(r"(?<!\w)\u0647")
_PRE_VOWEL_HEH = re.compile(r"\u0647(?=[\u06d5\u0627\u06c6\u0648\u06ce\u06cc])")
_WORD_FINAL_HEH = re.compile(r"\u0647(?!\w)")


def _normalize_base(text: str) -> str:
    text = text.replace("\u064a", "\u06cc")  # ي -> ی
    text = text.replace("\u0643", "\u06a9")  # ك -> ک
    text = text.replace("\u0640", "")        # tatweel
    text = re.sub(r"[\u064b-\u0652]", "", text)  # Arabic diacritics
    return " ".join(text.split())


def normalize_for_eval(text: str) -> str:
    """Normalization for WER/CER scoring (folds ھ -> ه for fair CV28 comparison)."""
    return _normalize_base(text.replace("\u06be", "\u0647"))


def normalize_kurdish(text: str) -> str:
    """Strict Sorani normalization: resolves ه (U+0647) to ھ (U+06BE) or ە (U+06D5)."""
    text = _normalize_base(text)
    text = _WORD_INITIAL_HEH.sub("\u06be", text)   # هەموو -> ھەموو
    text = _PRE_VOWEL_HEH.sub("\u06be", text)      # بەهۆی -> بەھۆی
    text = _WORD_FINAL_HEH.sub("\u06d5", text)     # باشه -> باشە
    return text


def is_arabic_keyboard_corrupted(text: str) -> bool:
    """Return True if a raw Sorani sentence looks typed with Arabic ه instead of ە.

    Run on raw text before `normalize_kurdish` so standalone به/له/که are caught.
    """
    norm = _normalize_base(text.replace("\u06be", "\u0647"))
    words = [w.strip(_EDGE_PUNCT) for w in norm.split()]
    if any(w in _ARABIC_KB_PARTICLES for w in words):
        return True
    if len(words) >= 3 and "\u06d5" not in norm and norm.count("\u0647") >= 2:
        return True
    return False


def apply_tech_terms(text: str) -> str:
    return _TECH_TERM_PATTERN.sub(lambda m: TECH_TERM_REPLACEMENTS[m.group(0)], text)


def clean_transcript(text: str) -> str:
    """Full inference cleanup: strict Sorani Unicode + dev-term replacements."""
    return apply_tech_terms(normalize_kurdish(text))
