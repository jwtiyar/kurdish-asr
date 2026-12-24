"""GUI smoke test: clicks the real window buttons with a WAV instead of the mic.

Run:
  .venv/bin/python test_gui.py

Uses Qt's offscreen platform, so no window pops up. Saves screenshots next to
the test output folder (/tmp/opencode) for inspection.
"""

import gc
import os
import sys
import tempfile
import time
import wave
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pyperclip
from faster_whisper.audio import decode_audio
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import dictate_gui

SAMPLE = Path(__file__).resolve().parent / "tests" / "sample.wav"
OUT = Path("/tmp/opencode")
app = QApplication(sys.argv)
app.setStyle("Fusion")
app.setStyleSheet(dictate_gui.STYLE)


class FakeRecorder:
    def __init__(self, audio=None, error=None):
        self.audio = audio
        self.error = error
        self.started = False

    def start(self):
        if self.error:
            raise RuntimeError(self.error)
        self.started = True

    def stop(self):
        return self.audio


def wait_until(predicate, timeout=90.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    return False


def click(button):
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    app.processEvents()


def record_and_stop(win, recorder):
    win.recorder = recorder
    click(win.record_btn)
    assert recorder.started, "Record click did not start the recorder"
    assert win.recording, "Window is not in recording state"
    assert win.record_btn.text() == "Stop"
    assert win.status.text().startswith("Recording"), win.status.text()
    click(win.record_btn)
    assert not win.recording
    assert win.record_btn.text() == "Record"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tmp_data_dir = tempfile.TemporaryDirectory()
    data_dir = Path(tmp_data_dir.name)
    played = []
    win = dictate_gui.DictationWindow(
        data_dir=data_dir, player=lambda a, sr: played.append((len(a), sr))
    )
    win.show()

    assert not win.record_btn.isEnabled(), "Record should be disabled while loading"
    assert not win.play_btn.isEnabled(), "Play should be disabled initially"
    assert not win.save_btn.isEnabled(), "Save Sample should be disabled initially"
    assert wait_until(lambda: win.record_btn.isEnabled(), 120), "model did not load"
    assert win.status.text() == "Ready", win.status.text()
    assert not win.hotwords_cb.isChecked(), "hotwords should be off by default"
    assert dictate_gui.clean_transcript("ئەی پی ئای و کۆمیت بکە") == "API و commit بکە"
    assert dictate_gui.clean_transcript("دەنگوباست چۆنە؟") == "دەنگوباست چۆنە؟"
    print("ok  model loaded, window ready, tech-term helper ok")

    # Microphone failure is shown in the window, not raised.
    win.recorder = FakeRecorder(error="no mic")
    click(win.record_btn)
    assert "Microphone error: no mic" in win.status.text(), win.status.text()
    assert not win.recording and win.record_btn.isEnabled()
    print("ok  mic error shown:", win.status.text())

    # A click-click with no audio is rejected before transcription.
    record_and_stop(win, FakeRecorder(np.zeros(100, dtype=np.float32)))
    assert win.status.text().startswith("Too short"), win.status.text()
    assert win.record_btn.isEnabled() and not win.transcript.toPlainText(), (
        f"enabled={win.record_btn.isEnabled()} text={win.transcript.toPlainText()!r}"
    )
    print("ok  too-short clip ignored")

    # One second of silence -> VAD finds no speech.
    record_and_stop(win, FakeRecorder(np.zeros(16000, dtype=np.float32)))
    assert wait_until(lambda: not win.busy and win.record_btn.isEnabled(), 60)
    assert win.status.text().startswith("No speech recognized"), win.status.text()
    assert not win.transcript.toPlainText()
    print("ok  silence handled:", win.status.text())

    # Keyboard shortcut: Ctrl+Shift+Space toggles recording while focused.
    # gc.collect() catches a dropped reference to the QShortcut object.
    gc.collect()
    app.processEvents()
    record_and_stop(win, FakeRecorder(np.zeros(100, dtype=np.float32)))
    win.recorder = FakeRecorder(np.zeros(100, dtype=np.float32))
    combo = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
    QTest.keyClick(win, Qt.Key.Key_Space, combo)
    app.processEvents()
    assert win.recording and win.recorder.started, "Ctrl+Shift+Space did not start recording"
    assert win.record_btn.text() == "Stop"
    QTest.keyClick(win, Qt.Key.Key_Space, combo)
    app.processEvents()
    assert not win.recording and win.record_btn.text() == "Record"
    assert win.status.text().startswith("Too short"), win.status.text()
    print("ok  Ctrl+Shift+Space toggles recording")

    # Real speech clip through the same Record/Stop path.
    audio = decode_audio(str(SAMPLE), sampling_rate=16000)
    win.recorder = FakeRecorder(audio)
    click(win.record_btn)
    assert win.record_btn.text() == "Stop" and win.recording
    assert wait_until(lambda: False, 0.3) is False  # let the timer tick
    assert win.status.text().startswith("Recording… 0:0"), win.status.text()
    win.grab().save(str(OUT / "dictate_gui_recording.png"))
    click(win.record_btn)
    assert win.record_btn.text() == "Record"
    assert win.status.text() == "Transcribing…", win.status.text()
    assert wait_until(lambda: not win.busy and win.record_btn.isEnabled(), 120)
    text = win.transcript.toPlainText()
    assert len(text) > 10, f"transcript too short: {text!r}"
    assert any("\u0600" <= ch <= "\u06ff" for ch in text), f"not Kurdish script: {text!r}"
    assert win.status.text().startswith("Done in "), win.status.text()
    assert "copied to clipboard" in win.status.text(), win.status.text()
    assert pyperclip.paste().strip() == text.strip(), "clipboard does not match transcript"
    assert win.copy_btn.isEnabled() and win.clear_btn.isEnabled()
    win.grab().save(str(OUT / "dictate_gui.png"))
    print("ok  transcribed:", text)
    print("ok  status:", win.status.text())

    # Play replays the last recorded clip before editing/saving (via Ctrl+P shortcut).
    assert win.play_btn.isEnabled(), "Play should be enabled after transcription"
    QTest.keyClick(win, Qt.Key.Key_P, Qt.KeyboardModifier.ControlModifier)
    app.processEvents()
    assert len(played) == 1 and played[0] == (len(audio), 16000), played
    assert win.status.text().startswith("Playing last clip"), win.status.text()
    print("ok  Ctrl+P replays recorded clip")

    # Editing the transcript and pressing Ctrl+Shift+C copies the edited text.
    edited = "تاقیکردنەوەی دەستکاریکراو"
    win.transcript.setPlainText(edited)
    app.processEvents()
    QTest.keyClick(
        win,
        Qt.Key.Key_C,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
    )
    app.processEvents()
    assert win.status.text() == "Copied to clipboard", win.status.text()
    assert pyperclip.paste().strip() == edited, pyperclip.paste()
    print("ok  Ctrl+Shift+C copies edited transcript")

    # Ctrl+S writes 0001.wav + metadata.tsv with the edited text and prevents double-save.
    assert win.save_btn.isEnabled(), "Save Sample should be enabled after transcription"
    QTest.keyClick(win, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
    app.processEvents()
    assert not win.save_btn.isEnabled(), "Save Sample should disable after saving to prevent duplicates"
    assert not win.play_btn.isEnabled(), "Play should disable after saving"
    assert "Saved 0001.wav" in win.status.text() and "1 total" in win.status.text(), win.status.text()
    wav_path = data_dir / "clips" / "0001.wav"
    meta_path = data_dir / "metadata.tsv"
    assert wav_path.is_file() and meta_path.is_file()
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000
    rows = meta_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 2 and rows[0] == "path\tsentence\tduration_s\traw_prediction"
    cols = rows[1].split("\t")
    assert len(cols) == 4, rows[1]
    assert cols[0] == "clips/0001.wav" and cols[1] == edited and cols[3] == text.strip(), rows[1]
    print("ok  Ctrl+S Save Sample wrote 0001.wav and 4-column metadata.tsv")

    # Ctrl+L clears the window.
    QTest.keyClick(win, Qt.Key.Key_L, Qt.KeyboardModifier.ControlModifier)
    app.processEvents()
    assert not win.transcript.toPlainText()
    assert win.status.text() == "Ready", win.status.text()
    assert not win.copy_btn.isEnabled() and not win.clear_btn.isEnabled() and not win.save_btn.isEnabled()
    print("ok  Ctrl+L clears the window")

    win.close()
    tmp_data_dir.cleanup()
    print("ALL GUI CHECKS PASSED")


if __name__ == "__main__":
    main()
