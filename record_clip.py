"""Record a microphone clip to a WAV file, e.g. to upload for online comparison.

Usage: .venv/bin/python record_clip.py myvoice.wav 10
"""

import sys
import wave

import numpy as np
import sounddevice as sd

out = sys.argv[1] if len(sys.argv) > 1 else "clip.wav"
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
print(f"Recording {seconds:g} s — speak now ...", flush=True)
audio = sd.rec(int(seconds * 16000), samplerate=16000, channels=1, dtype="float32")
sd.wait()
pcm = (np.clip(audio[:, 0], -1, 1) * 32767).astype("<i2")
with wave.open(out, "wb") as f:
    f.setnchannels(1)
    f.setsampwidth(2)
    f.setframerate(16000)
    f.writeframes(pcm.tobytes())
print(f"Saved {out}")
