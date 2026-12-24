"""Desktop dictation window for Central Kurdish (Sorani). CPU only.

Run:
  .venv/bin/python dictate_gui.py

Click Record, speak, click Stop. The transcript appears below and is copied
to the clipboard automatically. Ctrl+Shift+Space toggles recording while the
window has focus (Ctrl+Space is taken by Hyprland/Hex on this desktop).
"""

import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pyperclip
import sounddevice as sd
from faster_whisper import WhisperModel
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from kurdish_text import clean_transcript

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "ct2-ckb"
SAMPLE_RATE = 16000

BEAM_SIZE = 5

# Optional bias for heavy mixed Kurdish/English dictation (off by default
# because faster-whisper injects it into every clip and can alter Kurdish words).
HOTWORDS = "prompt API commit model chat code file script"

STYLE = """
QWidget { background: #16181d; color: #e6e9ef; font-size: 14px; }
QLabel#title { font-size: 22px; font-weight: 700; }
QLabel#subtitle { color: #9aa3b2; font-size: 12px; }
QLabel#status { color: #9aa3b2; font-size: 13px; }
QCheckBox { color: #9aa3b2; font-size: 12px; spacing: 6px; }
QTextEdit#transcript {
    background: #111318;
    border: 1px solid #2c323d;
    border-radius: 10px;
    padding: 12px;
    selection-background-color: #3a4a66;
}
QTextEdit#transcript:focus { border-color: #4a566b; }
QPushButton {
    background: #232833;
    border: 1px solid #2f3644;
    border-radius: 10px;
    padding: 10px 18px;
    font-size: 14px;
    font-weight: 600;
}
QPushButton:hover { background: #2b3140; }
QPushButton:pressed { background: #20242e; }
QPushButton:disabled { color: #5c6576; background: #1b1f27; border-color: #232833; }
QPushButton#record {
    background: #c94f5b;
    border: none;
    color: #ffffff;
    font-size: 16px;
}
QPushButton#record:hover { background: #d75e6a; }
QPushButton#record[recording="true"] { background: #e8b04a; color: #1a1a1a; }
QPushButton#record[recording="true"]:hover { background: #f0bd60; }
QPushButton#record:disabled { background: #3a2a2e; color: #8a6a70; }
"""


class Recorder:
    """16 kHz mono capture from the default input device."""

    def __init__(self) -> None:
        self._frames: list[np.ndarray] = []
        self._stream = None

    def start(self) -> None:
        self._frames = []

        def callback(indata, _frames, _time, _status):
            self._frames.append(indata.copy())

        stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        self._stream = stream

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if not self._frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self._frames)[:, 0]


def _default_play(audio: np.ndarray, sample_rate: int) -> None:
    sd.stop()
    sd.play(audio, sample_rate)


class DictationWindow(QWidget):
    model_loaded = Signal()
    model_failed = Signal(str)
    transcribed = Signal(str, float)
    transcribe_failed = Signal(str)

    def __init__(
        self,
        recorder: Recorder | None = None,
        data_dir: Path | None = None,
        player=None,
    ) -> None:
        super().__init__()
        self.recorder = recorder or Recorder()
        self.data_dir = data_dir or (ROOT / "my_data")
        self.player = player or _default_play
        self.model: WhisperModel | None = None
        self.recording = False
        self.busy = False  # transcribing
        self._started = 0.0
        self._last_audio: np.ndarray | None = None
        self._last_prediction: str = ""

        self.setWindowTitle("Kurdish Dictation")
        self.resize(560, 460)
        self.setMinimumSize(420, 360)

        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._tick)

        self._build_ui()

        self.model_loaded.connect(self._on_model_loaded)
        self.model_failed.connect(self._on_model_failed)
        self.transcribed.connect(self._on_transcribed)
        self.transcribe_failed.connect(self._on_transcribe_failed)

        self._set_status("Loading model…")
        threading.Thread(target=self._load_model, daemon=True).start()

    def _build_ui(self) -> None:
        title = QLabel("Kurdish Dictation")
        title.setObjectName("title")
        subtitle = QLabel("Central Kurdish (Sorani) · runs on this laptop, no internet")
        subtitle.setObjectName("subtitle")

        self.transcript = QTextEdit()
        self.transcript.setObjectName("transcript")
        self.transcript.setPlaceholderText("دەقی کوردی لێرە دەردەکەوێت…")
        self.transcript.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.transcript.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop
        )
        self.transcript.setAcceptRichText(False)
        font = QFont()
        font.setFamilies(["Noto Kufi Arabic", "Noto Sans Arabic", "DejaVu Sans"])
        font.setPointSize(15)
        self.transcript.setFont(font)
        pal = self.transcript.palette()
        pal.setColor(QPalette.ColorRole.Base, QColor("#111318"))
        pal.setColor(QPalette.ColorRole.Text, QColor("#e6e9ef"))
        pal.setColor(QPalette.ColorRole.PlaceholderText, QColor("#687082"))
        self.transcript.setPalette(pal)
        self.transcript.textChanged.connect(self._update_buttons)

        self.status = QLabel()
        self.status.setObjectName("status")
        self.status.setWordWrap(True)

        self.record_btn = QPushButton("Record")
        self.record_btn.setObjectName("record")
        self.record_btn.setMinimumHeight(54)
        self.record_btn.setEnabled(False)
        self.record_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.record_btn.setDefault(True)
        self.record_btn.clicked.connect(self._toggle_recording)

        self.copy_btn = QPushButton("Copy")
        self.copy_btn.setMinimumHeight(54)
        self.copy_btn.setEnabled(False)
        self.copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.copy_btn.setToolTip("Copy transcript to clipboard (Ctrl+Shift+C)")
        self.copy_btn.clicked.connect(self._copy)

        self.play_btn = QPushButton("Play")
        self.play_btn.setMinimumHeight(54)
        self.play_btn.setEnabled(False)
        self.play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_btn.setToolTip("Replay the last recorded clip (Ctrl+P)")
        self.play_btn.clicked.connect(self._play_last)

        self.save_btn = QPushButton("Save Sample")
        self.save_btn.setMinimumHeight(54)
        self.save_btn.setEnabled(False)
        self.save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_btn.setToolTip(
            "Save the last recording + edited transcript into my_data/ (Ctrl+S)"
        )
        self.save_btn.clicked.connect(self._save_sample)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setMinimumHeight(54)
        self.clear_btn.setEnabled(False)
        self.clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_btn.setToolTip("Clear transcript (Ctrl+L)")
        self.clear_btn.clicked.connect(self._clear)

        buttons = QHBoxLayout()
        buttons.setSpacing(10)
        buttons.addWidget(self.record_btn, 2)
        buttons.addWidget(self.play_btn, 1)
        buttons.addWidget(self.copy_btn, 1)
        buttons.addWidget(self.save_btn, 1)
        buttons.addWidget(self.clear_btn, 1)

        self.hotwords_cb = QCheckBox("English / dev hotwords")
        self.hotwords_cb.setChecked(False)
        self.hotwords_cb.setToolTip(
            "Biases decoding toward English dev terms (API, commit, prompt, ...). "
            "Leave off for pure Kurdish."
        )

        hint = QLabel(
            "Ctrl+Shift+Space Record · Ctrl+P Play · Ctrl+S Save · Ctrl+Shift+C Copy · Ctrl+L Clear"
        )
        hint.setObjectName("subtitle")
        hint.setWordWrap(True)

        footer = QHBoxLayout()
        footer.addWidget(hint)
        footer.addStretch(1)
        footer.addWidget(self.hotwords_cb)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(10)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(8)
        layout.addWidget(self.transcript, 1)
        layout.addWidget(self.status)
        layout.addLayout(buttons)
        layout.addLayout(footer)

        # Ctrl+Space is globally bound to Hex in Hyprland, so use Ctrl+Shift+Space.
        # Keep references on self: local QShortcut objects get garbage-collected.
        self.shortcut = QShortcut(QKeySequence("Ctrl+Shift+Space"), self)
        self.shortcut.activated.connect(self._toggle_recording)
        self._shortcuts = [
            self.shortcut,
            self._bind_shortcut("Ctrl+P", self._play_last),
            self._bind_shortcut("Ctrl+S", self._save_sample),
            self._bind_shortcut("Ctrl+Shift+C", self._copy),
            self._bind_shortcut("Ctrl+L", self._clear),
        ]

    def _bind_shortcut(self, keys: str, handler) -> QShortcut:
        sc = QShortcut(QKeySequence(keys), self)
        sc.activated.connect(handler)
        return sc

    # --- model loading (background thread) ---------------------------------

    def _load_model(self) -> None:
        try:
            model = WhisperModel(
                str(MODEL_DIR), device="cpu", compute_type="int8", cpu_threads=8
            )
        except Exception as exc:  # shown in the window
            self.model_failed.emit(str(exc))
        else:
            self.model = model
            self.model_loaded.emit()

    def _on_model_loaded(self) -> None:
        self._set_status("Ready")
        self.record_btn.setEnabled(True)
        self.record_btn.setFocus()

    def _on_model_failed(self, message: str) -> None:
        self._set_status(f"Could not load the model: {message}", error=True)

    # --- recording ----------------------------------------------------------

    def _toggle_recording(self) -> None:
        if self.busy or self.model is None:
            return
        if not self.recording:
            try:
                sd.stop()
            except Exception:
                pass
            try:
                self.recorder.start()
            except Exception as exc:
                self._set_status(f"Microphone error: {exc}", error=True)
                return
            self._started = time.time()
            self._set_recording(True)
            self._update_buttons()
            self.timer.start()
            self._tick()
        else:
            self._stop_recording()

    def _set_recording(self, on: bool) -> None:
        self.recording = on
        self.record_btn.setText("Stop" if on else "Record")
        self.record_btn.setProperty("recording", "true" if on else "false")
        self.record_btn.style().unpolish(self.record_btn)
        self.record_btn.style().polish(self.record_btn)

    def _tick(self) -> None:
        elapsed = int(time.time() - self._started)
        self._set_status(f"Recording… {elapsed // 60}:{elapsed % 60:02d}")

    def _stop_recording(self) -> None:
        self.timer.stop()
        self._set_recording(False)
        try:
            audio = self.recorder.stop()
        except Exception as exc:
            self._set_status(f"Microphone error: {exc}", error=True)
            return
        if len(audio) < SAMPLE_RATE * 0.3:
            self._set_status("Too short — click Record and speak a little longer")
            return
        self._last_audio = audio
        self._last_prediction = ""
        self.busy = True
        self.record_btn.setEnabled(False)
        self._update_buttons()
        self._set_status("Transcribing…")
        hotwords = HOTWORDS if self.hotwords_cb.isChecked() else None
        threading.Thread(
            target=self._transcribe, args=(audio, hotwords), daemon=True
        ).start()

    # --- transcription (background thread) ----------------------------------

    def _transcribe(self, audio: np.ndarray, hotwords: str | None = None) -> None:
        started = time.time()
        try:
            kwargs = {
                "language": "fa",  # Whisper has no Kurdish token
                "beam_size": BEAM_SIZE,
                "vad_filter": True,
                "condition_on_previous_text": False,  # stops hallucination loops
            }
            if hotwords:
                kwargs["hotwords"] = hotwords
            segments, _ = self.model.transcribe(audio, **kwargs)
            text = " ".join(s.text.strip() for s in segments).strip()
            text = clean_transcript(text)
        except Exception as exc:
            self.transcribe_failed.emit(str(exc))
        else:
            self.transcribed.emit(text, time.time() - started)

    def _on_transcribed(self, text: str, seconds: float) -> None:
        self.busy = False
        self.record_btn.setEnabled(True)
        self.record_btn.setFocus()
        if not text:
            self._last_audio = None
            self._last_prediction = ""
            self._update_buttons()
            self._set_status(f"No speech recognized ({seconds:.1f}s) — try again")
            return
        self._last_prediction = " ".join(text.split())
        self.transcript.setPlainText(text)
        self._update_buttons()
        if self._copy_to_clipboard(text):
            self._set_status(f"Done in {seconds:.1f}s · copied to clipboard")
        else:
            self._set_status(
                f"Done in {seconds:.1f}s · clipboard unavailable, press Copy"
            )

    def _on_transcribe_failed(self, message: str) -> None:
        self.busy = False
        self._last_audio = None
        self._last_prediction = ""
        self.record_btn.setEnabled(True)
        self._update_buttons()
        self._set_status(f"Transcription failed: {message}", error=True)

    # --- transcript actions -------------------------------------------------

    @staticmethod
    def _copy_to_clipboard(text: str) -> bool:
        try:
            pyperclip.copy(text)
            return True
        except Exception:
            return False

    def _copy(self) -> None:
        text = self.transcript.toPlainText().strip()
        if not text:
            return
        if self._copy_to_clipboard(text):
            self._set_status("Copied to clipboard")
        else:
            self._set_status("Clipboard unavailable on this system", error=True)

    def _play_last(self) -> None:
        if not self.play_btn.isEnabled():
            return
        if self._last_audio is None or len(self._last_audio) == 0:
            return
        try:
            self.player(self._last_audio, SAMPLE_RATE)
        except Exception as exc:
            self._set_status(f"Playback error: {exc}", error=True)
        else:
            duration_s = len(self._last_audio) / SAMPLE_RATE
            self._set_status(f"Playing last clip ({duration_s:.1f}s)…")

    def _save_sample(self) -> None:
        if not self.save_btn.isEnabled():
            return
        text = " ".join(self.transcript.toPlainText().split())
        if not text or self._last_audio is None or len(self._last_audio) == 0:
            return
        clips_dir = self.data_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self.data_dir / "metadata.tsv"

        existing = sorted(clips_dir.glob("*.wav"))
        next_num = 1
        for p in existing:
            if p.stem.isdigit():
                next_num = max(next_num, int(p.stem) + 1)
        filename = f"{next_num:04d}.wav"
        wav_path = clips_dir / filename

        pcm = (np.clip(self._last_audio, -1.0, 1.0) * 32767).astype("<i2")
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm.tobytes())

        duration_s = len(self._last_audio) / SAMPLE_RATE
        raw_pred = self._last_prediction
        write_header = not meta_path.exists()
        with meta_path.open("a", encoding="utf-8") as mf:
            if write_header:
                mf.write("path\tsentence\tduration_s\traw_prediction\n")
            mf.write(f"clips/{filename}\t{text}\t{duration_s:.2f}\t{raw_pred}\n")

        total = sum(1 for _ in meta_path.open("r", encoding="utf-8")) - 1
        self._last_audio = None
        self._last_prediction = ""
        self._update_buttons()
        self._set_status(f"Saved {filename} ({duration_s:.1f}s) · {total} total")
        self.record_btn.setFocus()

    def _clear(self) -> None:
        self.transcript.clear()
        self._last_audio = None
        self._last_prediction = ""
        self._update_buttons()
        if not self.recording and not self.busy and self.model is not None:
            self._set_status("Ready")
        self.record_btn.setFocus()

    def _update_buttons(self) -> None:
        has_text = bool(self.transcript.toPlainText().strip())
        has_audio = self._last_audio is not None and len(self._last_audio) > 0
        self.copy_btn.setEnabled(has_text)
        self.clear_btn.setEnabled(has_text)
        self.play_btn.setEnabled(has_audio and not self.recording and not self.busy)
        self.save_btn.setEnabled(
            has_text and has_audio and not self.recording and not self.busy
        )

    def _set_status(self, text: str, error: bool = False) -> None:
        self.status.setText(text)
        self.status.setStyleSheet("color: #ff8a80;" if error else "")

    def closeEvent(self, event) -> None:
        self.timer.stop()
        try:
            sd.stop()
        except Exception:
            pass
        if self.recording:
            try:
                self.recorder.stop()
            except Exception:
                pass
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("Kurdish Dictation")
    app.setDesktopFileName("kurdish-dictation")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = DictationWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
