"""UI rendering: microphone button geometry, labels and applied QSS colours.

Renders the real MainWindow offscreen and samples the actual pixels of the
button, so a stylesheet regression (wrong selector, wrong state) fails the
suite instead of silently shipping.
"""

from __future__ import annotations

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _harness
_harness.bootstrap()

import numpy as np
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication

from ui import main_window as mwmod
from ui.hotkey_handler import HotkeyHandler
from ui.main_window import MainWindow
from ui.tray_icon import TrayIcon

# Colours defined in ui/resources/style.qss for #micButton
STYLE_DISABLED = "#313244"
STYLE_IDLE = "#45475a"
STYLE_ACTIVE = "#f38ba8"


def main() -> int:
    HotkeyHandler.register = lambda self, cb: None
    TrayIcon.setup = lambda self, on_show=None, on_quit=None: None

    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei", 10))

    mwmod.AudioCapture.start = (
        lambda self, device_id=None, explicit_device=False:
        setattr(self, "_running", True)
    )
    mwmod.AudioCapture.stop = lambda self: setattr(self, "_running", False)
    mwmod.AudioCapture.begin_recording = lambda self: None
    mwmod.AudioCapture.end_recording = (
        lambda self: np.zeros(16000, dtype=np.float32)
    )

    def fake_switch(self, device_id):
        self.stop()
        self.clear_buffer()
        self.device_id = device_id
        self.start(device_id, explicit_device=True)

    def fake_start_system_audio(self):
        self._running = True
        self._stream_rate = self.sample_rate
        self._backend = "sounddevice"
        self._route = "fake system route"
        return self._route

    mwmod.AudioCapture.switch_device = fake_switch
    mwmod.AudioCapture.start_system_audio = fake_start_system_audio

    c = _harness.Checker("UI rendering: microphone button")

    mw = MainWindow()
    mw.resize(1180, 720)
    mw.show()
    _harness.pump(app, 0.3)

    def dominant_colour(widget) -> str:
        """Most common pixel colour inside a widget, from a fresh grab."""
        app.processEvents()
        img = mw.grab().toImage()
        top_left = widget.mapTo(mw, widget.rect().topLeft())
        counter: Counter[str] = Counter()
        for dx in range(4, max(5, widget.width() - 4), 3):
            for dy in range(3, max(4, widget.height() - 3), 2):
                counter[img.pixelColor(top_left.x() + dx,
                                       top_left.y() + dy).name()] += 1
        return counter.most_common(1)[0][0]

    btn = mw.answer_panel.mic_btn
    start_btn = mw.answer_panel.start_btn

    c.section("geometry")
    c.check("mic button has a real size", btn.width() > 40 and btn.height() > 20,
            f"{btn.width()}x{btn.height()}")
    c.check("mic button visible in idle", btn.isVisible())
    c.check("mic button sits right of the start button",
            btn.mapTo(mw, btn.rect().topLeft()).x()
            > start_btn.mapTo(mw, start_btn.rect().topLeft()).x(),
            f"start x={start_btn.mapTo(mw, start_btn.rect().topLeft()).x()}, "
            f"mic x={btn.mapTo(mw, btn.rect().topLeft()).x()}")
    c.check("both buttons on the same row",
            abs(btn.mapTo(mw, btn.rect().topLeft()).y()
                - start_btn.mapTo(mw, start_btn.rect().topLeft()).y()) < 6)
    c.check("mic button still inside the window",
            btn.mapTo(mw, btn.rect().topLeft()).x() + btn.width() <= mw.width())

    c.section("colours come from the stylesheet")
    c.check("disabled mic button uses the disabled style",
            dominant_colour(btn) == STYLE_DISABLED, dominant_colour(btn))

    mw._start_listening()
    _harness.pump(app, 0.3)
    c.check("enabled mic button uses the idle style",
            dominant_colour(btn) == STYLE_IDLE, dominant_colour(btn))

    mw._enter_mic_mode()
    _harness.pump(app, 0.3)
    c.check("active mic button turns pink/red",
            dominant_colour(btn) == STYLE_ACTIVE, dominant_colour(btn))

    mw._stop_listening()
    _harness.pump(app, 0.3)
    c.check("after stopping it reverts to the disabled style",
            dominant_colour(btn) == STYLE_DISABLED, dominant_colour(btn))

    c.section("labels")
    mw._start_listening()
    app.processEvents()
    c.check("idle text is the 'I want to speak' label",
            btn.text().endswith("我要发言"), btn.text())
    mw._enter_mic_mode()
    app.processEvents()
    c.check("active text is the 'finish' label",
            btn.text().endswith("结束发言"), btn.text())
    btn.setChecked(True)
    c.check("checked state matches mic mode", btn.isChecked())
    mw._stop_listening()
    app.processEvents()
    c.check("stop resets the label", btn.text().endswith("我要发言"), btn.text())
    c.check("stop disables the button", not btn.isEnabled())

    c.section("capture device picker")
    combo = mw.answer_panel.device_combo
    c.check("device picker exists in the panel", combo is not None)
    c.check("device picker offers the auto option",
            combo.itemData(0) is None, combo.itemText(0))
    c.check("device picker sits on the audio-level row",
            abs(combo.mapTo(mw, combo.rect().topLeft()).y()
                - mw.answer_panel.audio_level.mapTo(
                    mw, mw.answer_panel.audio_level.rect().topLeft()).y()) < 20,
            f"combo y={combo.mapTo(mw, combo.rect().topLeft()).y()}, "
            f"level y={mw.answer_panel.audio_level.mapTo(mw, mw.answer_panel.audio_level.rect().topLeft()).y()}")
    c.check("device picker is inside the window",
            combo.mapTo(mw, combo.rect().topLeft()).x() + combo.width() <= mw.width())
    c.check("device picker enabled while idle", combo.isEnabled())

    mw._start_listening()
    app.processEvents()
    c.check("device picker usable while listening", combo.isEnabled())

    mw._enter_mic_mode()
    app.processEvents()
    c.check("device picker disabled during microphone mode", not combo.isEnabled())

    mw._stop_listening()
    app.processEvents()
    c.check("device picker re-enabled after stopping", combo.isEnabled())

    return c.finish()


if __name__ == "__main__":
    sys.exit(main())
