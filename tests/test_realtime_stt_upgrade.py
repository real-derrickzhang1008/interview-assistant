"""Unit & headless-Qt verification for the <0.5s real-time STT + glossary upgrade.

100% offline / mocked LLM & cloud — ZERO real paid API calls.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
import os
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests._harness import Checker  # noqa: E402
from config.settings import DEFAULT_SETTINGS  # noqa: E402
from core.audio.vad import EnergyVAD, SileroVAD, SpeechSegment, create_vad  # noqa: E402
from core.stt.base import STTEngine, STTRouter  # noqa: E402
from core.stt.glossary import (  # noqa: E402
    DEFAULT_DOMAIN_PACKS,
    DOMAIN_HOTWORD_PACKS,
    apply_text_corrections,
    build_stt_hints,
    parse_correction_rules,
)
from core.stt.sensevoice_local import SenseVoiceLocalEngine  # noqa: E402
from core.stt.whisper_local import (  # noqa: E402
    WhisperLocalEngine,
    register_nvidia_cuda_dlls,
)
from core.llm.base import LLMClient, LLMRouter  # noqa: E402
from core.llm.prompt_builder import (  # noqa: E402
    build_system_prompt,
    build_user_message,
    build_user_message_merged,
)


class _RecordingSTTEngine(STTEngine):
    def __init__(self, text: str = "用 l l m 做 k 8 s 运维", lang: str = "zh") -> None:
        self._text = text
        self._lang = lang
        self.final_calls: list[dict] = []
        self.preview_calls: list[dict] = []

    @property
    def name(self) -> str:
        return "recording-local"

    def is_available(self) -> bool:
        return True

    def transcribe(
        self, audio, language=None, initial_prompt=None, hotwords=None
    ) -> str:
        text, _ = self.transcribe_with_language(
            audio, language, initial_prompt=initial_prompt, hotwords=hotwords
        )
        return text

    def transcribe_with_language(
        self, audio, language=None, initial_prompt=None, hotwords=None
    ) -> tuple[str, str]:
        self.final_calls.append(
            {
                "language": language,
                "initial_prompt": initial_prompt,
                "hotwords": hotwords,
            }
        )
        return self._text, self._lang

    def transcribe_fast_preview(
        self, audio, language=None, initial_prompt=None, hotwords=None
    ) -> str:
        self.preview_calls.append(
            {
                "language": language,
                "initial_prompt": initial_prompt,
                "hotwords": hotwords,
            }
        )
        return self._text


class _DummyWarmupLLM(LLMClient):
    def __init__(self) -> None:
        self.warmed = False

    @property
    def name(self) -> str:
        return "DummyLLM"

    def is_available(self) -> bool:
        return True

    async def warm_up(self) -> None:
        self.warmed = True

    async def generate_answer(
        self, question, profile_text, language="zh", user_message=None, **kwargs
    ) -> str:
        return "ok"


def main() -> int:
    c = Checker("Real-time STT (<0.5s) & Mixed-Language Glossary Upgrade")

    # ── 1. Neural Silero VAD & Fast Endpointing ──────────────────
    c.section("Neural Silero VAD & EnergyVAD streaming helpers")
    svad = create_vad("silero", sample_rate=16000, sensitivity=2, silence_timeout=0.50, min_speech_duration=0.35)
    c.check("create_vad('silero') constructs SileroVAD", isinstance(svad, SileroVAD))
    c.check("SileroVAD engine_name == 'silero'", svad.engine_name == "silero")

    # Pure silence should not trigger speech
    segs_zero = svad.process_audio(np.zeros(512 * 30, dtype=np.float32))
    c.check("SileroVAD stays quiet on silence", not svad.is_speaking and len(segs_zero) == 0)
    c.check("SileroVAD silence prob is low (<0.2)", svad.last_speech_prob < 0.2, f"prob={svad.last_speech_prob:.3f}")
    c.check("get_current_speech_audio() empty when idle", len(svad.get_current_speech_audio()) == 0)

    # Synthetic probability sequence: 15 speech frames (0.48s) -> 20 silence frames (0.64s)
    svad.reset()
    probs = iter([0.88] * 15 + [0.05] * 20)
    svad._infer_frame_prob = lambda _frame: next(probs, 0.02)  # type: ignore[method-assign]
    mid_segs = svad.process_audio(np.ones(512 * 10, dtype=np.float32) * 0.1)
    c.check("SileroVAD enters speaking state rapidly", svad.is_speaking and len(mid_segs) == 0)
    live_snap = svad.get_current_speech_audio(max_seconds=5.0)
    c.check("get_current_speech_audio() exposes in-progress utterance", len(live_snap) >= 512 * 10)

    end_segs = svad.process_audio(np.zeros(512 * 25, dtype=np.float32))
    c.check("SileroVAD finalizes 1 segment after ~0.50s silence", len(end_segs) == 1)
    if end_segs:
        seg_dur = len(end_segs[0].audio) / 16000.0
        c.check(
            "SileroVAD trims trailing silence cushion cleanly (<0.85s)",
            0.40 <= seg_dur <= 0.85,
            f"dur={seg_dur:.2f}s",
        )

    evad = create_vad("energy", sample_rate=16000, silence_timeout=0.55)
    c.check("create_vad('energy') constructs EnergyVAD", isinstance(evad, EnergyVAD))
    evad.process_audio(np.zeros(320 * 10, dtype=np.float32))
    evad.process_audio(np.full(320 * 10, 0.25, dtype=np.float32))
    c.check("EnergyVAD.get_current_speech_audio() non-empty during speech", len(evad.get_current_speech_audio()) > 0)

    # ── 2. Domain Glossary, Hotwords & Text Correction ───────────
    c.section("Domain glossary packs, hotword hints & post-STT correction")
    c.check(
        "All 6 target domain packs exist",
        all(k in DOMAIN_HOTWORD_PACKS for k in DEFAULT_DOMAIN_PACKS) and len(DEFAULT_DOMAIN_PACKS) == 6,
    )

    rules = parse_correction_rules("拉格=RAG\n萝拉微调 -> LoRA微调\ngo => Go\n# comment\n")
    c.check("parse_correction_rules parses =, ->, => and ignores comments", len(rules) == 3, str(rules))

    hints = build_stt_hints(
        custom_hotwords="DeepSeek, vLLM",
        profile_hotwords="FastAPI, Milvus",
        domain_packs=DEFAULT_DOMAIN_PACKS,
        correction_rules="拉格=RAG",
        stt_language="zh",
        position="AI 架构师",
    )
    c.check("Custom hotwords lead hotwords string", hints.hotwords.startswith("DeepSeek vLLM RAG"))
    c.check("Natural-language initial_prompt mentions role & Chinese+English context",
            "AI 架构师" in hints.initial_prompt and "DeepSeek" in hints.initial_prompt, hints.initial_prompt)
    c.check("Hotwords & prompt respect Whisper length budgets",
            len(hints.hotwords) <= 420 and len(hints.initial_prompt) <= 280)
    c.check("LLM glossary populated", "DeepSeek" in hints.llm_glossary and "RAG" in hints.llm_glossary)

    fixed_acronyms = apply_text_corrections("请问 L L M 结合 R A G 在 K 8 s 里怎么做 C I / C D 监控？")
    c.check(
        "Spaced mixed-language acronyms collapsed cleanly",
        "LLM" in fixed_acronyms and "RAG" in fixed_acronyms and "K8s" in fixed_acronyms and "CI/CD" in fixed_acronyms,
        fixed_acronyms,
    )

    fixed_phonetic = apply_text_corrections(
        "我们用库伯内提斯和普罗米修斯部署了拉格与萝拉微调，good 代码用 go 写，跑 pytorch 和 grpc 防止 oom",
        custom_rules=rules,
    )
    c.check("Built-in phonetic transliterations fixed", "Kubernetes" in fixed_phonetic and "Prometheus" in fixed_phonetic, fixed_phonetic)
    c.check("Custom homophone rules applied", "RAG" in fixed_phonetic and "LoRA微调" in fixed_phonetic, fixed_phonetic)
    c.check("ASCII rule respects word boundary ('good' untouched, 'go' -> 'Go')",
            "good 代码用 Go 写" in fixed_phonetic, fixed_phonetic)
    c.check("Canonical tech casing applied", "PyTorch" in fixed_phonetic and "gRPC" in fixed_phonetic and "OOM" in fixed_phonetic, fixed_phonetic)

    # ── 3. GPU Whisper Engine & Priority Preemption ──────────────
    c.section("GPU Whisper kwargs, CUDA discovery & preview priority preemption")
    register_nvidia_cuda_dlls()
    c.check("WhisperLocalEngine.get_cuda_status_text() works", bool(WhisperLocalEngine.get_cuda_status_text()))
    weng = WhisperLocalEngine(model_size="large-v3-turbo", device="auto", default_language="zh")
    weng._active_device = "cuda"
    kw_preview = weng._build_kwargs(language=None, initial_prompt="面试术语", hotwords="RAG K8s", fast_preview=True)
    kw_final = weng._build_kwargs(language=None, initial_prompt="面试术语", hotwords="RAG K8s", fast_preview=False)
    c.check("Fast preview uses beam_size=1, temperature=0.0, vad_filter=False",
            kw_preview["beam_size"] == 1 and kw_preview["temperature"] == 0.0 and kw_preview["vad_filter"] is False)
    c.check("Final pass passes native hotwords & disables redundant vad_filter",
            kw_final["hotwords"] == "RAG K8s" and kw_final["vad_filter"] is False and kw_final["language"] == "zh")
    c.check("GPU final pass uses beam_size=2", kw_final["beam_size"] == 2)

    # Priority preemption: preview yields immediately when final pass is waiting
    weng._loaded = True
    weng._model = object()
    weng._final_waiting = 1
    preempted = weng.transcribe_fast_preview(np.zeros(1600, dtype=np.float32))
    c.check("Preview yields immediately when final utterance is queued", preempted == "")
    weng._final_waiting = 0
    weng._model = None
    weng._loaded = False

    # ── 4. SenseVoiceLocalEngine (mocked recognizer) ─────────────
    c.section("SenseVoice local engine & tag/spacing cleanup")
    c.check("sherpa-onnx package detected", SenseVoiceLocalEngine.is_package_installed())
    sv_eng = SenseVoiceLocalEngine(language="auto")

    class _FakeSVStream:
        def __init__(self) -> None:
            self.result = types.SimpleNamespace(
                text="<|zh|><|NEUTRAL|><|Speech|>你 好 ， 这 个 K8s 怎么排查 OOM ？",
                lang="<|zh|>",
            )

        def accept_waveform(self, sr, samples):
            self.sr = sr

    class _FakeSVRecognizer:
        def create_stream(self):
            return _FakeSVStream()

        def decode_stream(self, stream):
            pass

    sv_eng._recognizer = _FakeSVRecognizer()
    sv_eng._loaded = True
    sv_txt, sv_lang = sv_eng.transcribe_with_language(np.zeros(1600, dtype=np.float32))
    c.check("SenseVoice strips special tags and CJK stray spaces",
            sv_txt == "你好，这个 K8s 怎么排查 OOM？" and sv_lang == "zh", f"{sv_txt!r} ({sv_lang})")

    # ── 5. STTRouter hotwords + corrections + latency telemetry ──
    c.section("STTRouter end-to-end forwarding & latency telemetry")
    rec_local = _RecordingSTTEngine("我们用库伯内提斯跑 l l m 和拉格", "zh")
    router = STTRouter()
    router.set_local(rec_local)
    router.set_hotwords("LLM RAG Kubernetes")
    router.set_initial_prompt("面试语境")
    router.set_default_language("zh")
    router.set_correction_rules([("拉格", "RAG")])

    out_txt, out_lang = router.transcribe_with_language(np.zeros(1600, dtype=np.float32))
    c.check("STTRouter applies corrections automatically on final text",
            "Kubernetes" in out_txt and "LLM" in out_txt and "RAG" in out_txt, out_txt)
    c.check("STTRouter forwards hotwords, prompt, default_language",
            rec_local.final_calls[-1] == {"language": "zh", "initial_prompt": "面试语境", "hotwords": "LLM RAG Kubernetes"})
    c.check("STTRouter records last_latency_ms >= 0", router.last_latency_ms >= 0.0)

    prev_txt = router.transcribe_preview(np.zeros(1600, dtype=np.float32))
    c.check("STTRouter preview uses transcribe_fast_preview and applies corrections",
            len(rec_local.preview_calls) == 1 and "Kubernetes" in prev_txt and "RAG" in prev_txt)

    # ── 6. LLM ASR tolerance prompt & warm_up ────────────────────
    c.section("LLM ASR-tolerant system prompt & connection warm-up")
    sp_zh = build_system_prompt("后端工程师", language="zh", glossary="RAG, Kubernetes, vLLM")
    c.check("System prompt injects ASR tolerance & glossary",
            "语音转写容错提示" in sp_zh and "RAG, Kubernetes, vLLM" in sp_zh)
    c.check("System prompt includes reasonable fabrication & tech/creative routing",
            "切勿强行拉扯弱相关经历" in sp_zh
            and "偏向技术性问题" in sp_zh
            and "偏向创造性/开放性问题" in sp_zh
            and "250-450 字" in sp_zh)
    um = build_user_message("如何优化 RAG 延迟？")
    c.check("User message reinforces type & relevance routing",
            "技术深度 / 创意与思路" in um and "如何优化 RAG 延迟？" in um)
    um_merged = build_user_message_merged("谈谈高并发设计", "往 Redis 缓存雪崩方向答")
    c.check("Merged user message guides instruction vs draft intent",
            "补充指令" in um_merged and "回答草稿" in um_merged)
    sp_ja = build_system_prompt("后端工程师", language="ja", glossary="RAG, K8s")
    c.check("Japanese prompt preserves furigana & rules 12/13",
            "12. 丁寧なビジネス日本語" in sp_ja and "13. 日本語の文章" in sp_ja)

    llm_router = LLMRouter()
    dummy_llm = _DummyWarmupLLM()
    llm_router.register("dummy", dummy_llm)
    llm_router.set_active("dummy")
    asyncio.run(llm_router.warm_up())
    c.check("LLMRouter.warm_up() warms active client", dummy_llm.warmed)

    # ── 7. Headless Qt SettingsDialog + MainWindow integration ───
    c.section("Headless Qt SettingsDialog & MainWindow integration")
    from PyQt6.QtWidgets import QApplication
    from ui.settings_dialog import SettingsDialog
    from ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    cfg = deepcopy(DEFAULT_SETTINGS)
    dlg = SettingsDialog(cfg, "zh")
    dlg.vad_engine.setCurrentIndex(dlg.vad_engine.findData("silero"))
    dlg.silence_to.setValue(0.45)
    dlg.local_backend.setCurrentIndex(dlg.local_backend.findData("sensevoice"))
    dlg.whisper_model.setCurrentText("large-v3-turbo")
    dlg.stt_language.setCurrentIndex(dlg.stt_language.findData("zh"))
    dlg.custom_hotwords.setText("LangGraph, SGLang")
    dlg.correction_rules.setPlainText("拉格=RAG")
    dlg._save_and_accept()
    saved = dlg.get_settings()
    c.check("SettingsDialog saves vad_engine & silence_timeout=0.45",
            saved["audio"]["vad_engine"] == "silero" and abs(saved["audio"]["silence_timeout"] - 0.45) < 1e-6)
    c.check("SettingsDialog saves dual backend, large-v3-turbo, language, rules",
            saved["stt"]["local"]["backend"] == "sensevoice"
            and saved["stt"]["local"]["model_size"] == "large-v3-turbo"
            and saved["stt"]["local"]["language"] == "zh"
            and saved["stt"]["local"]["correction_rules"] == "拉格=RAG")

    # MainWindow boot & hot-reload with mocked preload / settings (never touches user settings.json)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = deepcopy(DEFAULT_SETTINGS)
        tmp_cfg["audio"]["vad_engine"] = "silero"
        tmp_cfg["audio"]["silence_timeout"] = 0.50
        tmp_cfg["stt"]["local"]["backend"] = "whisper"
        tmp_cfg["stt"]["local"]["model_size"] = "tiny"
        with (
            mock.patch("ui.main_window.load_settings", return_value=tmp_cfg),
            mock.patch("ui.main_window.save_settings"),
            mock.patch("ui.main_window.MainWindow._start_background_stt_preload"),
            mock.patch("ui.hotkey_handler.HotkeyHandler.register", return_value=True),
            mock.patch("core.profile.manager.DB_PATH", Path(tmpdir) / "p.db"),
        ):
            mw = MainWindow()
            try:
                c.check("MainWindow uses SileroVAD by default", isinstance(mw.vad, SileroVAD))
                c.check("MainWindow uses 30ms VAD poll & 300ms preview cadence",
                        mw._vad_poll_ms == 30 and mw._cont_stt_interval == 10)
                c.check("MainWindow populates Whisper hotwords & LLM glossary at startup",
                        bool(mw.stt_router._hotwords) and bool(mw._llm_glossary))

                # Quick-switch backend via AnswerPanel
                mw.answer_panel.stt_backend_combo.setCurrentIndex(
                    mw.answer_panel.stt_backend_combo.findData("sensevoice")
                )
                c.check(
                    "One-click STT backend switcher swaps local engine to SenseVoice",
                    isinstance(mw.stt_router._local_engine, SenseVoiceLocalEngine),
                )

                # Hot-reload VAD back to energy
                new_cfg = deepcopy(mw.settings)
                new_cfg["audio"]["vad_engine"] = "energy"
                mw._apply_settings_hot_reload(mw.settings, new_cfg)
                c.check("Hot-reload switches VAD engine from Silero to Energy", isinstance(mw.vad, EnergyVAD))
            finally:
                mw._close_async_clients_and_loop()
                mw.close()
                app.processEvents()

    return c.finish()


if __name__ == "__main__":
    sys.exit(main())
