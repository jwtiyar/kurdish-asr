"""Shared Sorani Kurdish Unicode normalization, data filtering, and dev-term cleanup."""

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


def normalize_kurdish(text: str) -> str:
    """Normalize safe Unicode variants without conflating ه (U+0647) and ە (U+06D5)."""
    text = text.replace("\u06be", "\u0647")  # ھ (doachashmee) -> ه
    text = text.replace("\u064a", "\u06cc")  # ي -> ی
    text = text.replace("\u0643", "\u06a9")  # ك -> ک
    text = text.replace("\u0640", "")        # tatweel
    text = re.sub(r"[\u064b-\u0652]", "", text)  # Arabic diacritics
    return " ".join(text.split())


def is_arabic_keyboard_corrupted(text: str) -> bool:
    """Return True if a Sorani sentence looks typed with Arabic ه instead of ە."""
    norm = normalize_kurdish(text)
    words = [w.strip(_EDGE_PUNCT) for w in norm.split()]
    if any(w in _ARABIC_KB_PARTICLES for w in words):
        return True
    if len(words) >= 3 and "\u06d5" not in norm and norm.count("\u0647") >= 2:
        return True
    return False


def apply_tech_terms(text: str) -> str:
    return _TECH_TERM_PATTERN.sub(lambda m: TECH_TERM_REPLACEMENTS[m.group(0)], text)


def clean_transcript(text: str) -> str:
    """Full inference cleanup: safe Unicode normalization + dev-term replacements."""
    return apply_tech_terms(normalize_kurdish(text))
