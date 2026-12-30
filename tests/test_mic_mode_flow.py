"""Microphone-mode state machine: system audio -> microphone -> merged request.

Device I/O, STT and the LLM are faked so the whole flow can be driven
deterministically; the VAD, Qt signal wiring, settings and merge logic are the
real ones. This is the suite that guards the "我要发言" feature.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _harness
_harness.bootstrap()

import numpy as np
from PyQt6.QtWidgets import QApplication

from ui import main_window as mwmod
from ui.hotkey_handler import HotkeyHandler
from ui.main_window import AUDIO_IDLE, AUDIO_MIC, AUDIO_SYSTEM, MainWindow
from ui.tray_icon import TrayIcon


def main() -> int:
    # These two reach for real hooks (a global keyboard hook and a tray icon)
    # which are irrelevant to the state machine under test.
    HotkeyHandler.register = lambda self, cb: None
    TrayIcon.setup = lambda self, on_show=None, on_quit=None: None

    app = QApplication(sys.argv)

    # ── Fake device I/O ──
    switches: list[tuple] = []

    def fake_start(self, device_id=None, explicit_device=False):
        self._running = True
        self._stream_rate = self.sample_rate
        switches.append(("start", device_id, explicit_device))

    def fake_start_system_audio(self):
        self._running = True
        self._stream_rate = self.sample_rate
        self._backend = "sounddevice"
        self._route = "fake system route"
        switches.append(("start_system_audio", None, None))
        return self._route

    def fake_stop(self):
        self._running = False
        switches.append(("stop", None, None))

    def fake_switch(self, device_id):
        self.stop()
        self.clear_buffer()
        self.device_id = device_id
        self.start(device_id, explicit_device=True)
        switches.append(("switch", device_id, True))

    recording = {"on": False}
    MIC_AUDIO = np.random.uniform(-0.2, 0.2, 16000 * 2).astype(np.float32)

    def fake_begin_recording(self):
        recording["on"] = True
        switches.append(("begin_recording", None, None))

    def fake_end_recording(self):
        recording["on"] = False
        switches.append(("end_recording", None, None))
        return MIC_AUDIO

    mwmod.AudioCapture.start = fake_start
    mwmod.AudioCapture.start_system_audio = fake_start_system_audio
    mwmod.AudioCapture.stop = fake_stop
    mwmod.AudioCapture.switch_device = fake_switch
    mwmod.AudioCapture.begin_recording = fake_begin_recording
    mwmod.AudioCapture.end_recording = fake_end_recording

    c = _harness.Checker("Microphone mode state machine")

    # ── Fake STT ──
    stt_state = {"next": "", "calls": 0}

    def fake_transcribe(self, audio, language=None):
        stt_state["calls"] += 1
        self._last_language = "ja"
        return stt_state["next"]

    mw = MainWindow()
    # This state-machine test injects synthetic white noise as "speech";
    # neural SileroVAD properly rejects white noise, so use EnergyVAD here.
    from core.audio.vad import EnergyVAD
    mw.vad = EnergyVAD(
        sample_rate=mw.settings["audio"]["sample_rate"],
        sensitivity=mw.settings["audio"]["vad_sensitivity"],
        silence_timeout=mw.settings["audio"]["silence_timeout"],
        min_speech_duration=mw.settings["audio"]["min_speech_duration"],
    )
    mw.vad.set_segment_callback(mw._on_speech_segment)
    mw.stt_router.transcribe = fake_transcribe.__get__(
        mw.stt_router, type(mw.stt_router)
    )

    # ── Fake LLM ──
    llm_calls: list[dict] = []

    async def fake_generate(question, profile_text, language="zh", user_message=None):
        llm_calls.append(
            {"question": question, "language": language, "user_message": user_message}
        )
        return f"【回答{len(llm_calls)}】よろしくお願いいたします。"

    mw.llm_router.generate_answer = fake_generate

    # ── Ring-buffer injection (mimics AudioCapture._audio_callback) ──
    def write_chunk(data):
        cap = mw.audio_capture
        with cap._buffer_lock:
            n = len(data)
            if cap._write_pos + n <= len(cap._buffer):
                cap._buffer[cap._write_pos:cap._write_pos + n] = data
            else:
                first = len(cap._buffer) - cap._write_pos
                cap._buffer[cap._write_pos:] = data[:first]
                cap._buffer[:n - first] = data[first:]
            cap._write_pos = (cap._write_pos + n) % len(cap._buffer)

    def feed(n_chunks, kind):
        for _ in range(n_chunks):
            if kind == "speech":
                write_chunk(np.random.uniform(-0.3, 0.3, 1600).astype(np.float32))
            else:
                write_chunk(np.zeros(1600, dtype=np.float32))
            mw._vad_poll()
            app.processEvents()

    c.section("initial state")
    c.check("state starts idle", mw._audio_state == AUDIO_IDLE, mw._audio_state)
    c.check("mic button starts disabled", not mw.answer_panel.mic_btn.isEnabled())

    c.section("mic button while idle is refused")
    mw.toggle_mic_capture()
    c.check("still idle", mw._audio_state == AUDIO_IDLE, mw._audio_state)
    c.check("no device switch happened",
            not [s for s in switches if s[0] == "switch"])

    c.section("start listening -> SYSTEM state")
    mw.toggle_listening()
    app.processEvents()
    c.check("state is system", mw._audio_state == AUDIO_SYSTEM, mw._audio_state)
    c.check("capture started", mw.audio_capture.is_running)
    c.check("mic button enabled", mw.answer_panel.mic_btn.isEnabled())
    c.check("status bar shows system audio",
            "系统音频" in mw.status_bar.currentMessage(),
            mw.status_bar.currentMessage()[:60])

    c.section("interviewer speaks -> one dispatch, one answer")
    stt_state["next"] = "自己紹介をお願いします。"
    mw._process_segment_calls = 0
    _orig_process = mw._process_segment

    def counting_process(segment):
        mw._process_segment_calls += 1
        return _orig_process(segment)

    mw._process_segment = counting_process

    feed(12, "speech")
    feed(25, "silence")
    c.check("LLM answered the system segment",
            _harness.wait_for(app, lambda: len(llm_calls) >= 1),
            f"calls={len(llm_calls)}")
    c.check("segment dispatched exactly once (duplicate dispatch bug)",
            mw._process_segment_calls == 1,
            f"dispatches={mw._process_segment_calls}")
    c.check("system context accumulated",
            mw._system_context_text() == "自己紹介をお願いします。",
            repr(mw._system_context_text()))
    c.check("system language captured", mw._system_language == "ja", mw._system_language)
    c.check("legacy path still uses the question template (user_message is None)",
            llm_calls[0]["user_message"] is None)
    c.check("answer shown in panel",
            "回答1" in mw.answer_panel.answer_text.toPlainText())

    c.section("click mic -> MIC state, device switched, recording on")
    switches.clear()
    mw.toggle_mic_capture()
    app.processEvents()
    c.check("state is mic", mw._audio_state == AUDIO_MIC, mw._audio_state)
    c.check("device actually switched",
            any(s[0] == "switch" for s in switches), str(switches))
    switched_to = [s[1] for s in switches if s[0] == "switch"]
    c.check("switched to a real microphone, not Stereo Mix",
            bool(switched_to) and switched_to[0] == mw._resolve_mic_device_id(),
            str(switched_to))
    c.check("recording sink started", recording["on"])
    c.check("VAD polling stopped", not mw._vad_timer.isActive())
    c.check("mic button checked", mw.answer_panel.mic_btn.isChecked())
    c.check("mic button text switched",
            mw.answer_panel.mic_btn.text().endswith("结束发言"),
            mw.answer_panel.mic_btn.text())
    c.check("status bar shows microphone",
            "麦克风" in mw.status_bar.currentMessage(),
            mw.status_bar.currentMessage()[:60])

    c.section("live preview of own voice must NOT trigger the LLM")
    llm_before = len(llm_calls)
    stt_state["next"] = "チームの規模について伺いたいのですが"
    feed(12, "silence")
    mw._vad_poll()
    write_chunk(np.random.uniform(-0.3, 0.3, 16000).astype(np.float32))
    mw._run_mic_preview_stt()
    preview_ok = _harness.wait_for(
        app, lambda: "チームの規模" in mw.answer_panel.question_text.toPlainText(),
        timeout=8,
    )
    c.check("preview text reached the question box", preview_ok,
            mw.answer_panel.question_text.toPlainText()[:50])
    c.check("preview did NOT trigger an LLM request",
            len(llm_calls) == llm_before, f"{llm_before} -> {len(llm_calls)}")

    c.section("click again -> stop, transcribe, merge, send immediately")
    stt_state["next"] = "チームの規模について伺いたいのですが"
    mw.toggle_mic_capture()
    c.check("LLM called after mic stop",
            _harness.wait_for(app, lambda: len(llm_calls) >= 2),
            f"calls={len(llm_calls)}")
    c.check("state returned to idle (no auto-resume)",
            mw._audio_state == AUDIO_IDLE, mw._audio_state)
    c.check("capture stopped", not mw.audio_capture.is_running)
    c.check("recording sink closed", not recording["on"])
    c.check("mic button disabled again", not mw.answer_panel.mic_btn.isEnabled())
    c.check("mic button unchecked", not mw.answer_panel.mic_btn.isChecked())

    if len(llm_calls) >= 2:
        sent = llm_calls[1]["user_message"] or ""
        c.check("merged request sent instead of the template",
                llm_calls[1]["user_message"] is not None)
        c.check("merged request contains the interviewer's text",
                "自己紹介をお願いします。" in sent,
                sent.replace("\n", " | ")[:160])
        c.check("merged request contains my microphone text",
                "チームの規模について伺いたいのですが" in sent)
        c.check("merged request labels both sources",
                "系统音频" in sent and "麦克风" in sent)
        c.check("answer language follows the interviewer (ja)",
                llm_calls[1]["language"] == "ja", llm_calls[1]["language"])
        c.check("answer displayed after merge",
                _harness.wait_for(
                    app,
                    lambda: "回答2" in mw.answer_panel.answer_text.toPlainText(),
                    timeout=5.0,
                ))
        c.check("merge context reset after the answer",
                mw._system_context_text() == "", repr(mw._system_context_text()))
        c.check("question box shows both parts",
                "面试官" in mw.answer_panel.question_text.toPlainText()
                and "我" in mw.answer_panel.question_text.toPlainText())

    c.section("restart listening works after the microphone phase")
    mw.toggle_listening()
    app.processEvents()
    c.check("state is system again", mw._audio_state == AUDIO_SYSTEM, mw._audio_state)
    c.check("context starts empty", mw._system_context_text() == "")
    llm_before = len(llm_calls)
    stt_state["next"] = "弊社の志望動機を教えてください。"
    mw._process_segment_calls = 0
    feed(12, "speech")
    feed(25, "silence")
    c.check("system mode still generates answers",
            _harness.wait_for(app, lambda: len(llm_calls) > llm_before))
    c.check("still dispatched exactly once", mw._process_segment_calls == 1,
            f"dispatches={mw._process_segment_calls}")
    c.check("new context accumulated",
            mw._system_context_text() == "弊社の志望動機を教えてください。",
            repr(mw._system_context_text()))

    mw._stop_listening()
    app.processEvents()
    return c.finish()


if __name__ == "__main__":
    sys.exit(main())
