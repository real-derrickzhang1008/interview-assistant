"""App level: the real MainWindow driving the real capture stack.

Requires real audio devices (skips otherwise). Everything except the global
hotkey hook and the tray icon is genuine, so this is the closest automated
approximation of clicking "开始监听" in the app.

Checks that need audio to actually be playing are gated behind
``--with-audio``: a WASAPI loopback stream delivers nothing while the render
endpoint is idle, so asserting "audio arrived" without playing anything would
be asserting a falsehood.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _harness
_harness.bootstrap()

import numpy as np
from PyQt6.QtWidgets import QApplication

from config.settings import SETTINGS_FILE
from core.audio.capture import AudioCapture
from ui.hotkey_handler import HotkeyHandler
from ui.main_window import AUDIO_MIC, AUDIO_SYSTEM, MainWindow
from ui.tray_icon import TrayIcon


def main() -> int:
    c = _harness.Checker("App level with the real audio layer")
    if not _harness.audio_available(c):
        return c.finish()

    with_tone = _harness.tone_tests_allowed()

    # Switching the capture device persists to the real settings file, so the
    # original content is restored no matter how this suite ends.
    try:
        original_settings = (SETTINGS_FILE.read_text(encoding="utf-8")
                             if SETTINGS_FILE.exists() else None)
    except OSError:
        original_settings = None

    try:
        return _run(c, app_argv=sys.argv, with_tone=with_tone)
    finally:
        if original_settings is not None:
            try:
                SETTINGS_FILE.write_text(original_settings, encoding="utf-8")
            except OSError:
                pass


def _run(c: "_harness.Checker", app_argv, with_tone: bool) -> int:
    HotkeyHandler.register = lambda self, cb: None
    TrayIcon.setup = lambda self, on_show=None, on_quit=None: None

    app = QApplication(app_argv)
    mw = MainWindow()

    c.section("clicking 开始监听 (no sound required)")
    mw.toggle_listening()
    _harness.pump(app, 2.0)

    c.check("state is SYSTEM", mw._audio_state == AUDIO_SYSTEM, mw._audio_state)
    c.check("capture is running", mw.audio_capture.is_running)
    c.check("using WASAPI loopback",
            mw.audio_capture._backend == "wasapi_loopback",
            str(mw.audio_capture._backend))

    transcript = mw.answer_panel.transcript_text.toPlainText()
    route_lines = [ln for ln in transcript.splitlines() if "系统音频采集方式" in ln]
    print(f"    transcript: {route_lines[-1].strip() if route_lines else '(none)'}")
    c.check("transcript reports the capture route", bool(route_lines))
    c.check("transcript says WASAPI, not Stereo Mix",
            bool(route_lines) and "WASAPI" in route_lines[-1])
    c.check("status bar shows system audio",
            "系统音频" in mw.status_bar.currentMessage(),
            mw.status_bar.currentMessage()[:40])

    c.section("energy logging")
    mw._log_energy()
    _harness.pump(app, 0.3)
    energy_lines = [ln for ln in mw.answer_panel.transcript_text.toPlainText().splitlines()
                    if "RMS=" in ln]
    c.check("energy log line produced", bool(energy_lines))
    print(f"    {energy_lines[-1].strip() if energy_lines else ''}")

    c.section("level meter follows real audio")
    levels: list[float] = []
    original = mw.answer_panel.set_audio_level

    def capture_level(value):
        levels.append(value)
        original(value)

    try:
        mw.audio_level_signal.disconnect()
    except TypeError:
        pass
    mw.audio_level_signal.connect(capture_level)

    if with_tone:
        _harness.play_test_tone(amplitude=0.02)   # intentionally audible
        _harness.pump(app, 1.2)
        import sounddevice as sd
        sd.stop()
        print(f"    {len(levels)} level updates, max={max(levels) if levels else 0:.4f}")
        c.check("UI received level updates", len(levels) > 0, f"{len(levels)}")
        c.check("level rose during playback", max(levels) > 0.05,
                f"max={max(levels) if levels else 0:.4f}")
        buffer_peak = float(np.max(np.abs(mw.audio_capture.get_recent_audio(1.0))))
        c.check("ring buffer carries the played audio", buffer_peak > 1e-6,
                f"{buffer_peak:.6f}")
    else:
        c.skip("level meter / ring buffer content",
               "needs --with-audio (nothing is playing, so a loopback "
               "endpoint correctly delivers no data)")

    c.section("switching the capture device while listening")
    endpoints = AudioCapture.list_render_endpoints()
    non_default = next((e for e in endpoints if not e.is_default), None)
    if non_default is None:
        c.skip("live device switch", "only one playback endpoint is present")
    else:
        before = mw.audio_capture.route_description
        mw._apply_output_device(non_default.endpoint_id, non_default.name)
        _harness.pump(app, 1.0)
        after = mw.audio_capture.route_description
        print(f"    before: {before}")
        print(f"    after : {after}")

        c.check("still listening after the switch", mw._audio_state == AUDIO_SYSTEM,
                mw._audio_state)
        c.check("capture still running", mw.audio_capture.is_running)
        c.check("route now names the chosen device", non_default.name in after, after)
        c.check("chosen endpoint is actually captured",
                mw.audio_capture._loopback.endpoint_id == non_default.endpoint_id)
        c.check("setting persisted in memory",
                mw.settings["audio"]["output_device_id"] == non_default.endpoint_id)
        switch_lines = [ln for ln in
                        mw.answer_panel.transcript_text.toPlainText().splitlines()
                        if "采集设备已切换" in ln]
        c.check("transcript reports the switch", bool(switch_lines))
        print(f"    {switch_lines[-1].strip() if switch_lines else '(no line)'}")

        mw._apply_output_device(None, "")
        _harness.pump(app, 1.0)
        c.check("switching back to auto keeps working",
                mw.audio_capture.is_running and mw._audio_state == AUDIO_SYSTEM)
        c.check("auto is stored as None",
                mw.settings["audio"]["output_device_id"] is None,
                repr(mw.settings["audio"]["output_device_id"]))

    c.section("microphone mode through the real stack")
    mw.toggle_mic_capture()
    _harness.pump(app, 1.5)
    c.check("entered mic mode", mw._audio_state == AUDIO_MIC, mw._audio_state)
    c.check("mic backend is sounddevice",
            mw.audio_capture._backend == "sounddevice")
    c.check("recording sink armed", mw.audio_capture.is_recording)
    c.check("mic button shows the finish label",
            mw.answer_panel.mic_btn.text().endswith("结束发言"),
            mw.answer_panel.mic_btn.text())

    _harness.pump(app, 1.0)
    mic_audio = mw.audio_capture.end_recording()
    c.check("microphone captured buffers (a device stream always does)",
            len(mic_audio) > 0, f"{len(mic_audio)} samples")

    mw._stop_listening()
    _harness.pump(app, 0.5)
    c.check("stopped cleanly", not mw.audio_capture.is_running)
    c.check("mic button disabled after stop",
            not mw.answer_panel.mic_btn.isEnabled())

    return c.finish()


if __name__ == "__main__":
    sys.exit(main())
