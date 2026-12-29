"""Comprehensive headless regression tests for all bug fixes and UX upgrades.

Zero real API calls are made: all LLM and STT engines are faked/mocked, and
profile tests run against an isolated temporary SQLite database. Never writes
to the user's real ~/.interview-assistant/settings.json.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
import ctypes
import os
import sqlite3
import sys
import tempfile
import threading
import types
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _harness
_harness.bootstrap()

import numpy as np
from PyQt6.QtWidgets import QApplication

from config.settings import DEFAULT_SETTINGS
from core.audio.capture import AudioCapture
from core.audio.vad import EnergyVAD
from core.audio.wasapi_loopback import BUFFER_DURATION_100NS, _PROPVARIANT
from core.llm.base import LLMRouter
from core.llm.claude_client import ClaudeClient
from core.llm.openai_client import OpenAIClient
from core.llm.prompt_builder import build_system_prompt, sanitize_history
from core.profile.manager import Profile, ProfileManager
from core.stt.base import STTEngine, STTRouter
from core.stt.cloud_engines import OpenAIWhisperEngine
from core.stt.whisper_local import WhisperLocalEngine
from ui import main_window as mwmod
from ui.hotkey_handler import HotkeyHandler
from ui.main_window import AUDIO_IDLE, AUDIO_MIC, AUDIO_SYSTEM, MainWindow
from ui.settings_dialog import SettingsDialog
from ui.tray_icon import TrayIcon


class _DummySTTEngine(STTEngine):
    def __init__(self, label: str, reply: str, lang: str = "zh", available: bool = True):
        self._label = label
        self._reply = reply
        self._lang = lang
        self._available = available
        self.calls: list[dict] = []

    @property
    def name(self) -> str:
        return self._label

    def is_available(self) -> bool:
        return self._available

    @property
    def is_ready_nonblocking(self) -> bool:
        return self._available

    def transcribe(self, audio, language=None, initial_prompt=None) -> str:
        text, _ = self.transcribe_with_language(
            audio, language=language, initial_prompt=initial_prompt
        )
        return text

    def transcribe_with_language(self, audio, language=None, initial_prompt=None):
        self.calls.append({"language": language, "initial_prompt": initial_prompt})
        return self._reply, self._lang


def main() -> int:
    c = _harness.Checker("Bug fixes & high-priority UX regression suite")
    app = QApplication(sys.argv)

    # ── 1. WASAPI loopback struct & buffer safety ────────────────
    c.section("WASAPI struct alignment & buffer size")
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        c.check(
            "x64 _PROPVARIANT is full 24 bytes (no PropVariantClear overflow)",
            ctypes.sizeof(_PROPVARIANT) == 24,
            f"sizeof={ctypes.sizeof(_PROPVARIANT)}",
        )
    c.check(
        "WASAPI buffer >= 50 ms (safe for Windows 15.6 ms timer granularity)",
        BUFFER_DURATION_100NS >= 500_000,
        f"{BUFFER_DURATION_100NS / 10_000:.1f} ms",
    )

    # ── 2. AudioCapture drain cursor & mic deduplication ─────────
    c.section("AudioCapture incremental drain & mic deduplication")
    cap = AudioCapture(sample_rate=16000, buffer_duration=2.0)
    c.check("empty buffer drains 0 samples", len(cap.drain_new_audio()) == 0)

    chunk1 = np.arange(1600, dtype=np.float32)
    cap._push_audio(chunk1)
    d1 = cap.drain_new_audio()
    c.check("first drain returns exact 1600 samples", len(d1) == 1600 and np.allclose(d1, chunk1))
    c.check("second drain with no new audio returns 0 samples (no overlap)",
            len(cap.drain_new_audio()) == 0)

    # Wrap-around test
    big = np.ones(31000, dtype=np.float32)
    cap._push_audio(big)
    d2 = cap.drain_new_audio()
    c.check("wrap-around drain returns exact 31000 samples", len(d2) == 31000)

    # Recording sink lock test
    cap.begin_recording()
    cap._push_audio(np.ones(160, dtype=np.float32))
    rec = cap.end_recording()
    cap._push_audio(np.ones(160, dtype=np.float32))
    c.check("end_recording returns captured audio and stops sink",
            len(rec) == 160 and not cap.is_recording and cap.recorded_duration == 0.0)

    # Physical microphone deduplication
    c.check(
        "distinct physical mics are NOT collapsed together",
        not AudioCapture._is_same_physical_device(
            "Microphone (Realtek(R) Audio)",
            "Microphone (USB Condenser Mic)",
        ),
    )
    c.check(
        "Chinese distinct physical mics are NOT collapsed together",
        not AudioCapture._is_same_physical_device(
            "麦克风 (Realtek(R) Audio)",
            "麦克风 (AirPods Hands-Free)",
        ),
    )
    c.check(
        "MME 31-char truncated name collapses with full WASAPI name",
        AudioCapture._is_same_physical_device(
            "Microphone Array (Intel® Smart",
            "Microphone Array (Intel® Smart Sound Technology for Digital Microphones)",
        ),
    )
    c.check(
        "WDM-KS empty-paren clone collapses with WASAPI entry",
        AudioCapture._is_same_physical_device(
            "Microphone Array 1 ()",
            "Microphone Array (Intel® Smart Sound Technology)",
        ),
    )

    # ── 3. EnergyVAD fixes ───────────────────────────────────────
    c.section("EnergyVAD: instance state, noise cleanup, min_speech_duration")
    vad16 = EnergyVAD(sample_rate=16000, sensitivity=2, silence_timeout=1.0, min_speech_duration=0.5)
    vad8 = EnergyVAD(sample_rate=8000, sensitivity=2, silence_timeout=1.0, min_speech_duration=0.5)
    c.check(
        "FRAME_SAMPLES is instance-scoped (not class-mutated)",
        vad16.FRAME_SAMPLES == 320 and vad8.FRAME_SAMPLES == 160,
        f"16k={vad16.FRAME_SAMPLES}, 8k={vad8.FRAME_SAMPLES}",
    )

    # Short noise spike (< 5 frames = 100ms) followed by silence must clear _speech_buffer
    loud_3frames = np.full(320 * 3, 0.2, dtype=np.float32)
    silence_5frames = np.zeros(320 * 5, dtype=np.float32)
    vad16.process_audio(loud_3frames)
    vad16.process_audio(silence_5frames)
    c.check("aborted noise spike cleared from _speech_buffer", len(vad16._speech_buffer) == 0)

    # 0.2s speech (< min_speech_duration=0.5s) + 1.2s silence MUST be discarded
    vad16.reset()
    vad16.process_audio(np.zeros(320 * 10, dtype=np.float32))  # settle noise floor
    short_speech = np.full(320 * 10, 0.25, dtype=np.float32)   # 0.20s
    long_silence = np.zeros(320 * 60, dtype=np.float32)        # 1.20s
    segs_short = vad16.process_audio(short_speech) + vad16.process_audio(long_silence)
    c.check(
        "short speech (0.2s < 0.5s) is rejected even after 1.2s trailing silence",
        len(segs_short) == 0,
        f"got {len(segs_short)} segments",
    )

    # 0.8s speech (>= 0.5s) + 1.2s silence succeeds and trims excess trailing silence
    vad16.reset()
    vad16.process_audio(np.zeros(320 * 10, dtype=np.float32))
    real_speech = np.full(320 * 40, 0.25, dtype=np.float32)    # 0.80s
    segs_real = vad16.process_audio(real_speech) + vad16.process_audio(long_silence)
    c.check("valid speech (0.8s) emits 1 segment", len(segs_real) == 1)
    if segs_real:
        seg_dur = len(segs_real[0].audio) / 16000.0
        c.check(
            "excess trailing silence trimmed (duration < 1.3s instead of 2.0s)",
            0.75 <= seg_dur <= 1.3,
            f"dur={seg_dur:.2f}s",
        )

    # Uneven chunk sizes preserve remainder samples across calls
    vad16.reset()
    vad16.process_audio(np.zeros(100, dtype=np.float32))
    c.check("sub-frame remainder buffered cleanly", len(vad16._remainder) == 100)
    vad16.process_audio(np.zeros(220, dtype=np.float32))
    c.check("remainder combined into full frame", len(vad16._remainder) == 0)

    # ── 4. STT Router & Engines (mocked, 0 real calls) ───────────
    c.section("STT routing, preview cost guard, hotwords, WAV clipping")
    router = STTRouter()
    local_eng = _DummySTTEngine("local-dummy", "本地结果", "zh", available=True)
    cloud_eng = _DummySTTEngine("cloud-dummy", "云端结果", "en", available=True)
    router.set_local(local_eng)
    router.set_cloud(cloud_eng)
    router.set_initial_prompt("Python, PyQt6, Kubernetes")

    router.set_preferred_engine("cloud")
    txt, lang = router.transcribe_with_language(np.zeros(1600, dtype=np.float32))
    c.check("preferred_engine='cloud' uses cloud first", txt == "云端结果" and lang == "en")
    c.check(
        "hotword initial_prompt forwarded to engine",
        cloud_eng.calls[-1]["initial_prompt"] == "Python, PyQt6, Kubernetes",
    )

    cloud_calls_before = len(cloud_eng.calls)
    preview_in_cloud_mode = router.transcribe_preview(np.zeros(1600, dtype=np.float32))
    c.check(
        "transcribe_preview NEVER calls cloud STT when preferred='cloud'",
        preview_in_cloud_mode == "" and len(cloud_eng.calls) == cloud_calls_before,
    )

    # Even when local returns empty in local mode, preview must NOT fall back to cloud
    empty_local = _DummySTTEngine("empty-local", "", "auto", available=True)
    router.set_local(empty_local)
    router.set_preferred_engine("local")
    router.transcribe_preview(np.zeros(1600, dtype=np.float32))
    c.check(
        "transcribe_preview NEVER falls back to paid cloud STT",
        len(cloud_eng.calls) == cloud_calls_before,
    )

    # Cloud WAV clipping check (values > 1.0 must clip to +32767, never wrap negative!)
    cloud_real = OpenAIWhisperEngine(api_key="dummy-unused")
    overdriven = np.array([1.5, -1.5, 0.5], dtype=np.float32)
    wav_bytes = cloud_real._audio_to_wav(overdriven, sample_rate=16000)
    pcm_samples = np.frombuffer(wav_bytes[44:], dtype=np.int16)
    c.check(
        "WAV conversion clips float32 >1.0 without int16 wrap-around",
        int(pcm_samples[0]) == 32767 and int(pcm_samples[1]) == -32767,
        str(pcm_samples.tolist()),
    )

    # CUDA detection without torch does not raise
    cuda_ok = isinstance(WhisperLocalEngine._detect_cuda(), bool)
    c.check("WhisperLocalEngine._detect_cuda() works without torch", cuda_ok)

    # ── 5. Prompt Builder & LLM Clients (mocked, 0 real calls) ───
    c.section("Prompt builder, history sanitization & LLM streaming (mocked)")
    sp = build_system_prompt("姓名: 测试", language="ja", job_description="后端工程师 Go/K8s")
    c.check("system prompt contains bullet-first sections",
            "【核心要点】" in sp and "【口语回答】" in sp)
    c.check("system prompt injects JD section", "后端工程师 Go/K8s" in sp)
    c.check("Japanese rules preserve furigana & fixed numbering",
            "12. 丁寧なビジネス日本語" in sp and "13. 日本語の文章" in sp and "読み仮名" in sp)

    dirty_hist = [
        {"role": "assistant", "content": "orphan"},
        {"role": "user", "content": "q1"},
        {"role": "user", "content": "dup-user"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "trailing-unanswered"},
    ]
    cleaned = sanitize_history(dirty_hist)
    c.check(
        "sanitize_history enforces strict user/assistant pairs",
        cleaned == [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}],
        str(cleaned),
    )

    # OpenAIClient provider labels
    gem = OpenAIClient(api_key="k", model="gemini-2.5-flash", provider_label="Gemini")
    ds = OpenAIClient(api_key="k", model="deepseek-chat", provider_label="DeepSeek")
    c.check("OpenAIClient displays true provider label",
            gem.name == "Gemini (gemini-2.5-flash)" and ds.name == "DeepSeek (deepseek-chat)",
            f"{gem.name} | {ds.name}")

    # Mock OpenAIClient empty response -> proper error (not str(message) repr!)
    class _FakeEmptyCompletions:
        async def create(self, **kwargs):
            msg = types.SimpleNamespace(content="", reasoning_content=None, text=None)
            choice = types.SimpleNamespace(finish_reason="stop", message=msg)
            return types.SimpleNamespace(choices=[choice])

    gem._client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=_FakeEmptyCompletions()))
    empty_res = asyncio.run(gem.generate_answer("test?", "profile"))
    c.check("OpenAIClient empty content returns clean error (not repr)",
            empty_res.startswith("错误：API 返回了空内容"), empty_res)

    # Mock OpenAIClient streaming response
    class _FakeStreamCompletions:
        def __init__(self):
            self.last_kwargs = None

        async def create(self, **kwargs):
            self.last_kwargs = kwargs
            async def _gen():
                for part in ["【核心要点】\n- 要点A\n", "\n【口语回答】\n你好！"]:
                    delta = types.SimpleNamespace(content=part)
                    choice = types.SimpleNamespace(delta=delta, finish_reason=None)
                    yield types.SimpleNamespace(choices=[choice])
            return _gen()

    fake_oai_stream = _FakeStreamCompletions()
    ds._client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=fake_oai_stream))
    received_chunks: list[str] = []
    streamed = asyncio.run(
        ds.generate_answer(
            "追问一下",
            "简历",
            language="zh",
            history=[{"role": "user", "content": "q0"}, {"role": "assistant", "content": "a0"}],
            job_description="目标JD",
            on_chunk=received_chunks.append,
        )
    )
    c.check("OpenAIClient streams chunks incrementally", len(received_chunks) == 2)
    c.check("OpenAIClient streamed full answer matches", "要点A" in streamed and "你好！" in streamed)
    c.check("OpenAIClient includes history messages", len(fake_oai_stream.last_kwargs["messages"]) == 4)

    # Mock ClaudeClient streaming response
    claude = ClaudeClient(api_key="k", model="claude-sonnet-4-5-20250929")
    claude_captured: dict = {}

    class _FakeClaudeStreamCtx:
        def __init__(self, kwargs):
            claude_captured.update(kwargs)

        async def __aenter__(self):
            async def _text_iter():
                yield "【核心要点】\n- "
                yield "Claude流式"
            return types.SimpleNamespace(text_stream=_text_iter())

        async def __aexit__(self, *args):
            return False

    claude._client = types.SimpleNamespace(
        messages=types.SimpleNamespace(stream=lambda **kw: _FakeClaudeStreamCtx(kw))
    )
    claude_chunks: list[str] = []
    claude_ans = asyncio.run(
        claude.generate_answer(
            "自我介绍",
            "简历",
            language="ja",
            history=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
            job_description="日本SaaS后端",
            on_chunk=claude_chunks.append,
        )
    )
    c.check("ClaudeClient streams chunks incrementally", claude_chunks == ["【核心要点】\n- ", "Claude流式"])
    c.check("ClaudeClient sends history + JD in system prompt",
            len(claude_captured["messages"]) == 3 and "日本SaaS后端" in claude_captured["system"])

    # ── 6. ProfileManager migration & JD persistence ─────────────
    c.section("ProfileManager migration & job_description persistence")
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "sub" / "profiles.db"
        db_file.parent.mkdir(parents=True, exist_ok=True)
        # Create a legacy table WITHOUT job_description
        conn = sqlite3.connect(str(db_file))
        conn.execute("""
            CREATE TABLE profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL DEFAULT '',
                desired_position TEXT NOT NULL DEFAULT '',
                skills TEXT NOT NULL DEFAULT '[]',
                work_experience TEXT NOT NULL DEFAULT '',
                project_experience TEXT NOT NULL DEFAULT '',
                education TEXT NOT NULL DEFAULT '',
                free_text TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT ''
            )
        """)
        conn.execute("INSERT INTO profiles (name) VALUES ('LegacyUser')")
        conn.commit()
        conn.close()

        pm = ProfileManager(db_path=db_file)
        legacy = pm.get_latest()
        c.check("legacy DB auto-migrated cleanly", legacy is not None and legacy.name == "LegacyUser")
        legacy.job_description = "目标公司：ABC，后端开发"
        saved_p = pm.save(legacy)
        c.check("job_description persisted in SQLite",
                saved_p.job_description == "目标公司：ABC，后端开发")

    # ── 7. SettingsDialog provider switch & round-trip ───────────
    c.section("SettingsDialog provider edits preservation & new options")
    s_init = deepcopy(DEFAULT_SETTINGS)
    dlg = SettingsDialog(s_init, "zh")

    # Edit openai, switch to deepseek, edit deepseek, switch to claude, edit claude
    dlg.llm_provider.setCurrentText("openai")
    dlg.oai_api_key.setText("dummy-openai-key")
    dlg.oai_model.setText("gpt-4.1")
    dlg.oai_base_url.setText("https://proxy‑example.com/v1")  # unicode hyphen

    dlg.llm_provider.setCurrentText("deepseek")
    dlg.oai_api_key.setText("dummy-deepseek-key")
    dlg.oai_model.setText("deepseek-chat")

    dlg.llm_provider.setCurrentText("claude")
    dlg.claude_api_key.setText("dummy-claude-key")
    dlg.claude_model.setCurrentText("claude-custom-model-2026")
    dlg.claude_base_url.setText("https://claude－proxy.example.com")

    dlg.mic_auto_resume.setChecked(True)
    dlg.stealth_mode.setChecked(False)
    dlg.window_opacity.setValue(85)
    dlg.history_turns.setValue(7)
    dlg.llm_streaming.setChecked(False)
    dlg.boss_hotkey_input.setText("ctrl+alt+h")
    dlg.mic_hotkey_input.setText("ctrl+alt+m")
    dlg.cloud_base_url.setText("https://stt－proxy.example.com/v1")
    dlg.custom_hotwords.setText("Kubernetes, マイクロサービス")

    # Verify model cache indicator & mocked connection test buttons (0 real API calls)
    c.check("model cache status label is populated",
            bool(dlg.model_cache_label.text().strip()),
            dlg.model_cache_label.text())

    from ui import settings_dialog as sdmod
    orig_test_llm = sdmod.test_llm_connection
    orig_test_stt = sdmod.test_cloud_stt_connection
    tested_payloads: list[tuple] = []
    sdmod.test_llm_connection = lambda p, k, m, u="": (
        tested_payloads.append(("llm", p, k, m, u)) or (True, "✓ 模拟连接成功 (10 ms)")
    )
    sdmod.test_cloud_stt_connection = lambda k, u="": (
        tested_payloads.append(("stt", k, u)) or (True, "✓ 模拟STT成功 (12 ms)")
    )
    try:
        dlg.cloud_api_key.setText("dummy-stt-key")
        dlg._on_test_llm_clicked()
        dlg._on_test_stt_clicked()
        c.check("LLM connection test button updates status asynchronously",
                _harness.wait_for(app, lambda: "模拟连接成功" in dlg.llm_test_status.text(), timeout=5),
                dlg.llm_test_status.text())
        c.check("Cloud STT connection test button updates status asynchronously",
                _harness.wait_for(app, lambda: "模拟STT成功" in dlg.stt_test_status.text(), timeout=5),
                dlg.stt_test_status.text())
    finally:
        sdmod.test_llm_connection = orig_test_llm
        sdmod.test_cloud_stt_connection = orig_test_stt

    # Also test connection_test validation guards (no network call)
    from core.llm.connection_test import test_llm_connection, test_cloud_stt_connection
    ok_empty_llm, msg_empty_llm = test_llm_connection("openai", "", "gpt-4o")
    ok_empty_stt, msg_empty_stt = test_cloud_stt_connection("")
    c.check("connection_test rejects empty LLM key locally", not ok_empty_llm and "API Key" in msg_empty_llm)
    c.check("connection_test rejects empty STT key locally", not ok_empty_stt and "API Key" in msg_empty_stt)

    dlg._save_and_accept()
    out = dlg.get_settings()

    c.check("openai edits survived provider switch",
            out["llm"]["openai"]["api_key"] == "dummy-openai-key"
            and out["llm"]["openai"]["model"] == "gpt-4.1")
    c.check("openai base_url unicode hyphen normalized",
            out["llm"]["openai"]["base_url"] == "https://proxy-example.com/v1",
            out["llm"]["openai"]["base_url"])
    c.check("deepseek edits survived provider switch",
            out["llm"]["deepseek"]["api_key"] == "dummy-deepseek-key")
    c.check("claude editable model accepted custom string",
            out["llm"]["claude"]["model"] == "claude-custom-model-2026")
    c.check("claude base_url unicode hyphen normalized",
            out["llm"]["claude"]["base_url"] == "https://claude-proxy.example.com")
    c.check("new audio/llm/ui settings persisted",
            out["audio"]["mic_auto_resume"] is True
            and out["ui"]["stealth_mode"] is False
            and out["ui"]["window_opacity"] == 85
            and out["llm"]["history_turns"] == 7
            and out["llm"]["streaming"] is False
            and out["ui"]["boss_hotkey"] == "ctrl+alt+h"
            and out["ui"]["mic_hotkey"] == "ctrl+alt+m"
            and out["stt"]["cloud"]["base_url"] == "https://stt-proxy.example.com/v1"
            and out["stt"]["local"]["custom_hotwords"] == "Kubernetes, マイクロサービス")

    # ── 8. MainWindow end-to-end UX & bug fixes (all mocked) ─────
    c.section("MainWindow: button reset, streaming, lock, history, manual, hot-reload")

    # Prevent real hooks, real tray, real disk settings mutation, or Whisper download
    HotkeyHandler.register = lambda self, cb: None
    TrayIcon.setup = lambda self, on_show=None, on_quit=None: None
    orig_load = mwmod.load_settings
    orig_save = mwmod.save_settings
    orig_preload = MainWindow._start_background_stt_preload

    saved_snapshots: list[dict] = []
    mwmod.load_settings = lambda: deepcopy(DEFAULT_SETTINGS)
    mwmod.save_settings = lambda cfg: saved_snapshots.append(deepcopy(cfg))
    MainWindow._start_background_stt_preload = lambda self: None

    # Stub audio I/O
    mwmod.AudioCapture.start = lambda self, device_id=None, explicit_device=False: setattr(self, "_running", True)
    mwmod.AudioCapture.stop = lambda self: setattr(self, "_running", False)
    mwmod.AudioCapture.start_system_audio = lambda self: (
        setattr(self, "_running", True)
        or setattr(self, "_backend", "sounddevice")
        or setattr(self, "_route", "fake route")
        or "fake route"
    )
    mwmod.AudioCapture.switch_device = lambda self, dev_id: (
        self.stop(), self.clear_buffer(), setattr(self, "device_id", dev_id), self.start(dev_id, True)
    )
    mwmod.AudioCapture.begin_recording = lambda self: setattr(self, "_recording", True)
    mwmod.AudioCapture.end_recording = lambda self: (
        setattr(self, "_recording", False) or np.random.uniform(-0.2, 0.2, 16000).astype(np.float32)
    )
    mwmod.AudioCapture.resolve_microphone_device = classmethod(lambda cls, did, dname="": 1)

    try:
        mw = MainWindow()
        mw.show()
        _harness.pump(app, 0.1)

        # Fake STT & Streaming LLM
        stt_calls = {"count": 0, "next": "第一题", "lang": "en"}

        def _fake_transcribe_with_lang(audio, language=None, **kwargs):
            stt_calls["count"] += 1
            return stt_calls["next"], stt_calls["lang"]

        mw.stt_router.transcribe_with_language = _fake_transcribe_with_lang
        mw.stt_router.transcribe_preview = lambda audio, language=None: _fake_transcribe_with_lang(audio)[0]

        llm_log: list[dict] = []

        async def _fake_generate_ex(
            question, profile_text, language="zh", user_message=None,
            *, history=None, job_description="", on_chunk=None
        ):
            idx = len(llm_log) + 1
            llm_log.append({
                "question": question,
                "language": language,
                "history": list(history or []),
                "jd": job_description,
                "streamed": on_chunk is not None,
            })
            chunks = [f"【核心要点】\n- 要点{idx}\n", f"\n【口语回答】\n回答{idx}内容"]
            if on_chunk:
                for ch in chunks:
                    on_chunk(ch)
            return "".join(chunks)

        mw.llm_router.generate_answer_ex = _fake_generate_ex

        # 8a. Mic mode exit resets start_btn!
        mw.toggle_listening()
        app.processEvents()
        mw.toggle_mic_capture()
        app.processEvents()
        mw.toggle_mic_capture()
        c.check("mic exit resets start_btn unchecked", not mw.answer_panel.start_btn.isChecked())
        c.check("mic exit resets start_btn text to 开始监听",
                mw.answer_panel.start_btn.text() == "开始监听",
                mw.answer_panel.start_btn.text())
        c.check("mic exit streamed answer 1 into panel",
                _harness.wait_for(app, lambda: "回答1内容" in mw.answer_panel.answer_text.toPlainText()))
        c.check("streaming callback was used", llm_log[0]["streamed"] is True)

        # 8b. Answer lock protects displayed text while saving new answer to history
        mw.answer_panel.lock_answer_btn.setChecked(True)
        app.processEvents()

        # Quick language lock to Japanese + JD snapshot check
        mw.profile_panel.jd_text.setPlainText("Go分布式岗位")
        mw.answer_panel.set_answer_language("ja")
        mw._on_answer_language_changed("ja")

        # Edit question & manually regenerate (tests editable question + multi-turn history + lock)
        mw.answer_panel.question_text.setPlainText("第二题：高并发怎么优化？")
        mw.answer_panel._on_regenerate_clicked()
        c.check("manual regenerate called LLM (#2)",
                _harness.wait_for(app, lambda: len(llm_log) >= 2))
        _harness.pump(app, 0.2)

        c.check("answer language lock forced 'ja'", llm_log[1]["language"] == "ja")
        c.check("multi-turn history passed from Q1 to Q2", len(llm_log[1]["history"]) == 2,
                f"history_len={len(llm_log[1]['history'])}")
        c.check("JD snapshot passed to LLM", llm_log[1]["jd"] == "Go分布式岗位")
        c.check("locked answer kept Answer 1 on screen",
                "回答1内容" in mw.answer_panel.answer_text.toPlainText())
        c.check("locked badge shows +1新",
                "+1新" in mw.answer_panel.history_label.text(),
                mw.answer_panel.history_label.text())

        # Unlocking reveals latest answer (#2), and prev button goes back to #1
        mw.answer_panel.lock_answer_btn.setChecked(False)
        app.processEvents()
        c.check("unlocking shows Answer 2",
                "回答2内容" in mw.answer_panel.answer_text.toPlainText())
        mw.answer_panel._show_prev_answer()
        app.processEvents()
        c.check("history prev navigates back to Answer 1",
                "回答1内容" in mw.answer_panel.answer_text.toPlainText())

        # 8c. New interview session clears multi-turn history & QA history
        mw.answer_panel._on_new_session_clicked()
        app.processEvents()
        c.check("new session cleared QA history & conversation memory",
                mw.answer_panel.history_label.text() == "0 / 0"
                and len(mw._snapshot_history()) == 0)

        # 8d. Thread-safe profile snapshot & smart JD/project/custom hotwords
        mw.profile_panel.project_exp.setPlainText("订单中台 | 后端 | 2025")
        mw.profile_panel.jd_text.setPlainText("熟悉 Kubernetes 与 マイクロサービス 架构")
        mw.settings["stt"]["local"]["custom_hotwords"] = "Antigravity"
        mw._sync_stt_hotwords()
        hw = mw.stt_router._initial_prompt
        c.check("smart hotwords extract custom + project + JD tech/katakana terms",
                "Antigravity" in hw and "订单中台" in hw and "Kubernetes" in hw and "マイクロサービス" in hw,
                hw)

        worker_out = {}
        def _read_from_worker():
            worker_out["jd"] = mw.profile_panel.get_job_description()
        t = threading.Thread(target=_read_from_worker)
        t.start()
        t.join(timeout=3.0)
        c.check("worker thread reads JD snapshot safely",
                "Kubernetes" in worker_out.get("jd", ""))

        # 8d-2. One-click toolbar Auto/Manual mode toggle & mic hotkey tooltip
        c.check("mic button tooltip displays mic_hotkey",
                "ctrl+shift+m" in mw.answer_panel.mic_btn.toolTip(),
                mw.answer_panel.mic_btn.toolTip())
        mw.answer_panel.auto_mode_btn.click()
        app.processEvents()
        c.check("toolbar toggle switched to manual mode",
                mw._auto_mode is False and "手动" in mw.answer_panel.auto_mode_btn.text(),
                mw.answer_panel.auto_mode_btn.text())
        mw.answer_panel.auto_mode_btn.click()
        app.processEvents()
        c.check("toolbar toggle switched back to auto mode",
                mw._auto_mode is True and "自动" in mw.answer_panel.auto_mode_btn.text(),
                mw.answer_panel.auto_mode_btn.text())

        # 8e. Idle continuous STT guard (no repeated calls when buffer cursor unchanged)
        mw.toggle_listening()
        app.processEvents()
        mw._last_preview_cursor = mw.audio_capture.write_cursor_state
        before_stt = stt_calls["count"]
        mw._run_continuous_stt()
        _harness.pump(app, 0.15)
        c.check("idle continuous STT skips when cursor unchanged",
                stt_calls["count"] == before_stt)

        # 8f. Manual mode (auto_mode=False) updates question without calling LLM
        mw._auto_mode = False
        llm_before = len(llm_log)
        stt_calls["next"] = "手动模式识别到的问题"
        from core.audio.vad import SpeechSegment
        mw._on_speech_segment(SpeechSegment(np.zeros(16000, dtype=np.float32), 0.0, 1.0))
        c.check("manual mode updates question box",
                _harness.wait_for(
                    app,
                    lambda: "手动模式识别到的问题" in mw.answer_panel.question_text.toPlainText(),
                ))
        _harness.pump(app, 0.2)
        c.check("manual mode did NOT auto-trigger LLM", len(llm_log) == llm_before)

        # 8g. System context rolling cap
        for i in range(15):
            mw._append_system_context(f"句子{i}")
        c.check("system context bounded by rolling cap",
                len(mw._system_context_parts) <= 6,
                f"parts={len(mw._system_context_parts)}")

        # 8h. Mic auto-resume option
        mw.settings["audio"]["mic_auto_resume"] = True
        mw.toggle_mic_capture()
        app.processEvents()
        c.check("entered mic mode for auto-resume test", mw._audio_state == AUDIO_MIC)
        mw.toggle_mic_capture()
        app.processEvents()
        c.check("mic_auto_resume=True automatically resumes AUDIO_SYSTEM",
                mw._audio_state == AUDIO_SYSTEM and mw.answer_panel.start_btn.isChecked())

        # 8i. Boss key hide/show & stealth toggle
        c.check("window visible before boss key", mw.isVisible())
        mw._toggle_window_visibility()
        app.processEvents()
        c.check("boss key hides window", not mw.isVisible())
        mw._toggle_window_visibility()
        app.processEvents()
        c.check("boss key restores window", mw.isVisible())

        # 8j. Settings hot-reload updates VAD, STT, LLM, opacity, auto_mode immediately
        new_cfg = deepcopy(mw.settings)
        new_cfg["audio"]["vad_sensitivity"] = 3
        new_cfg["audio"]["silence_timeout"] = 1.2
        new_cfg["stt"]["engine"] = "cloud"
        new_cfg["llm"]["provider"] = "gemini"
        new_cfg["ui"]["auto_mode"] = True
        new_cfg["ui"]["window_opacity"] = 80
        new_cfg["ui"]["stealth_mode"] = False
        old_cfg = mw.settings
        mw.settings = new_cfg
        mw._apply_settings_hot_reload(old_cfg, new_cfg)
        app.processEvents()

        c.check("hot-reload updated VAD silence_timeout", abs(mw.vad.silence_timeout - 1.2) < 1e-6)
        c.check("hot-reload updated STT preferred engine", mw.stt_router.preferred_engine == "cloud")
        c.check("hot-reload updated LLM active provider", "Gemini" in mw.llm_router.active_name,
                mw.llm_router.active_name)
        c.check("hot-reload updated window opacity", abs(mw.windowOpacity() - 0.8) < 0.02,
                f"{mw.windowOpacity():.2f}")
        c.check("hot-reload updated auto_mode badge", mw._auto_mode is True)
        c.check("hot-reload synced stealth button", not mw.answer_panel.stealth_btn.isChecked())

        mw._stop_listening()
        mw._close_async_clients_and_loop()
        mw.close()
    finally:
        mwmod.load_settings = orig_load
        mwmod.save_settings = orig_save
        MainWindow._start_background_stt_preload = orig_preload

    return c.finish()


if __name__ == "__main__":
    sys.exit(main())
