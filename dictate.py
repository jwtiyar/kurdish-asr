"""Local Central Kurdish dictation. Push-to-talk, CPU only.

Setup:
  python3 -m venv .venv && . .venv/bin/activate
  pip install faster-whisper sounddevice numpy
  # copy the ct2-ckb/ folder from the Kaggle output next to this file
  python dictate.py
"""

import re
import time

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

MODEL_DIR = "ct2-ckb"
SAMPLE_RATE = 16000

BEAM_SIZE = 5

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


def apply_tech_terms(text: str) -> str:
    return _TECH_TERM_PATTERN.sub(lambda m: TECH_TERM_REPLACEMENTS[m.group(0)], text)

model = WhisperModel(
    MODEL_DIR, device="cpu", compute_type="int8", cpu_threads=8
)


def record() -> np.ndarray:
    frames: list[np.ndarray] = []

    def callback(indata, _frames, _time, _status):
        frames.append(indata.copy())

    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback
    ):
        input("  recording... press Enter to stop")
    return np.concatenate(frames)[:, 0] if frames else np.zeros(0, dtype="float32")


def main() -> None:
    while True:
        input("\nEnter to record, Ctrl-C to quit")
        audio = record()
        if len(audio) < SAMPLE_RATE * 0.3:
            print("  too short, ignored")
            continue

        started = time.time()
        segments, _ = model.transcribe(
            audio,
            language="fa",                 # Whisper has no Kurdish token
            beam_size=BEAM_SIZE,
            vad_filter=True,
            condition_on_previous_text=False,   # stops hallucination loops
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        text = apply_tech_terms(text)
        print(f"\n{text}\n  [{time.time() - started:.1f}s]")

        try:
            import pyperclip

            pyperclip.copy(text)
            print("  copied to clipboard")
        except Exception:
            pass


if __name__ == "__main__":
    main()
