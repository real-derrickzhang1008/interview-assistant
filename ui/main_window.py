"""Main application window - integrates all modules."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from typing import Optional

import numpy as np

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QCloseEvent, QShowEvent
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QMainWindow,
    QSplitter,
    QStatusBar,
    QWidget,
)

from config.settings import load_settings, save_settings
from utils.i18n import tr
from utils.window_stealth import apply_window_stealth

from core.audio.capture import AudioCapture
from core.audio.vad import EnergyVAD, SileroVAD, SpeechSegment, create_vad
from core.stt.base import STTRouter
from core.stt.glossary import (
    DEFAULT_DOMAIN_PACKS,
    build_stt_hints,
    parse_correction_rules,
)
from core.stt.sensevoice_local import SenseVoiceLocalEngine
from core.stt.whisper_local import WhisperLocalEngine
from core.stt.cloud_engines import OpenAIWhisperEngine
from core.llm.base import LLMRouter
from core.llm.claude_client import ClaudeClient
from core.llm.openai_client import OpenAIClient
from core.llm.prompt_builder import build_user_message, build_user_message_merged

from ui.profile_panel import ProfilePanel
from ui.answer_panel import AnswerPanel
from ui.hotkey_handler import HotkeyHandler
from ui.tray_icon import TrayIcon

logger = logging.getLogger(__name__)

# ── Audio capture states ──
AUDIO_IDLE = "idle"      # not capturing
AUDIO_SYSTEM = "system"  # capturing system audio (the interviewer)
AUDIO_MIC = "mic"        # capturing the user's own microphone

# Display names for OpenAI-compatible providers
_PROVIDER_LABELS = {
    "openai": "OpenAI",
    "gemini": "Gemini",
    "deepseek": "DeepSeek",
    "custom": "Custom",
}

# Bounds on accumulated system-audio context for microphone merging
_MAX_CONTEXT_PARTS = 6
_MAX_CONTEXT_CHARS = 2000


def _normalize_url(url: str) -> str:
    """Normalize a URL: strip whitespace, fix common unicode hyphen issues."""
    url = url.strip()
    url = url.replace("‑", "-")  # non-breaking hyphen
    url = url.replace("‒", "-")  # figure dash
    url = url.replace("–", "-")  # en dash
    url = url.replace("－", "-")  # fullwidth hyphen-minus
    return url


class MainWindow(QMainWindow):
    """Main window orchestrating audio capture, STT, LLM, and UI."""

    # Signals for cross-thread UI updates
    status_signal = pyqtSignal(str, str)
    question_signal = pyqtSignal(str)
    answer_signal = pyqtSignal(str)
    answer_stream_start_signal = pyqtSignal(int, str)       # generation, question
    answer_stream_chunk_signal = pyqtSignal(int, str)       # generation, delta
    answer_stream_done_signal = pyqtSignal(int, str, str)   # generation, question, full
    audio_level_signal = pyqtSignal(float)
    transcript_signal = pyqtSignal(str, str)                # text, tag
    stt_ready_signal = pyqtSignal(bool, str)                # ok, engine_name
    audio_disconnected_signal = pyqtSignal(str)             # disconnect reason

    # Hotkey signals (marshal keyboard hook thread callbacks onto Qt GUI thread)
    hotkey_capture_signal = pyqtSignal()
    hotkey_boss_signal = pyqtSignal()
    hotkey_mic_signal = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.settings = load_settings()
        self.lang = self.settings["ui"]["language"]

        # Init backend modules
        self._init_audio()
        self._init_stt()
        self._init_llm()
        self._init_hotkeys()
        self._init_tray()

        # ── Runtime state (must exist before the UI is built) ──
        self._processing = False
        self._auto_mode = bool(self.settings["ui"].get("auto_mode", True))
        self._cont_stt_counter = 0
        self._vad_poll_ms = 30        # 30ms VAD polling (down from 100ms)
        self._cont_stt_interval = 10  # 10 * 30ms = 300ms live caption refresh
        self._streaming_question = ""
        self._stt_generation = 0
        self._last_valid_question = ""
        self._llm_glossary = ""

        # Single-flight + staleness guards for continuous / mic live preview
        self._preview_lock = threading.Lock()
        self._preview_in_flight = False
        self._last_preview_cursor: tuple[int, int] = (-1, -1)
        self._last_preview_speech_samples: int = 0

        # Audio source state machine
        self._audio_state = AUDIO_IDLE
        self._mic_started_at: float = 0.0
        self._mic_max_secs: float = 180.0

        # Text recognised from system audio for microphone merge (rolling cap)
        self._system_context_parts: list[str] = []
        self._context_lock = threading.Lock()
        self._context_pending = 0

        # Multi-turn conversation history for follow-up questions
        self._history_lock = threading.Lock()
        self._conversation_history: list[dict[str, str]] = []

        # LLM serialisation & stale-response guard
        self._llm_lock = threading.Lock()
        self._llm_generation = 0
        self._active_stream_generation = 0
        self._system_language = "auto"

        self._mic_preview_counter = 0
        self._mic_preview_timer: Optional[QTimer] = None
        self._mic_stop_timer: Optional[QTimer] = None
        self._mic_elapsed_timer: Optional[QTimer] = None

        # Build UI
        self._setup_ui()
        self._apply_style()
        self._setup_timers()

        # Connect signals
        self._connect_signals()

        # Sync initial Whisper hotwords from loaded profile + custom settings
        self._sync_stt_hotwords()

        # Async loop for LLM calls
        self._async_loop: Optional[asyncio.AbstractEventLoop] = None
        self._async_thread: Optional[threading.Thread] = None
        self._start_async_loop()

        # Log startup info (non-blocking!) & preload local Whisper in background
        self._log_startup_info()
        self._start_background_stt_preload()

    # ── Initialization ──────────────────────────────────────────

    def _init_audio(self) -> None:
        """Initialize audio capture and VAD."""
        audio_cfg = self.settings["audio"]
        self.audio_capture = AudioCapture(
            sample_rate=audio_cfg["sample_rate"],
            buffer_duration=audio_cfg["buffer_duration"],
        )
        self.audio_capture.output_endpoint_id = (
            audio_cfg.get("output_device_id") or None
        )
        self.vad = create_vad(
            engine=audio_cfg.get("vad_engine", "silero"),
            sample_rate=audio_cfg["sample_rate"],
            sensitivity=audio_cfg["vad_sensitivity"],
            silence_timeout=audio_cfg["silence_timeout"],
            min_speech_duration=audio_cfg["min_speech_duration"],
        )
        self.audio_capture.set_level_callback(
            lambda level: self.audio_level_signal.emit(level)
        )
        self.audio_capture.set_disconnect_callback(
            lambda reason: self.audio_disconnected_signal.emit(reason)
        )
        self.vad.set_segment_callback(self._on_speech_segment)

    def _configure_hf_mirror(self) -> None:
        """Apply HuggingFace mirror environment variables from settings."""
        hf_mirror = _normalize_url(
            self.settings["stt"]["local"].get("hf_mirror", "")
        )
        if hf_mirror:
            os.environ["HF_ENDPOINT"] = hf_mirror
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            logger.info(f"Set HF_ENDPOINT={hf_mirror} (Xet disabled)")

    def _build_local_stt_engine(self, stt_cfg: dict):
        """Instantiate the configured local STT backend (Whisper or SenseVoice)."""
        local_cfg = stt_cfg.get("local", {})
        backend = (local_cfg.get("backend", "whisper") or "whisper").lower()
        stt_lang = (local_cfg.get("language", "zh") or "auto").lower()
        if backend == "sensevoice":
            return SenseVoiceLocalEngine(language=stt_lang)
        return WhisperLocalEngine(
            model_size=local_cfg.get("model_size", "large-v3-turbo"),
            device=local_cfg.get("device", "auto"),
            compute_type=local_cfg.get("compute_type", "auto"),
            default_language=stt_lang,
        )

    def _init_stt(self) -> None:
        """Initialize STT engine router without blocking on model load."""
        stt_cfg = self.settings["stt"]
        self._configure_hf_mirror()

        self.stt_router = STTRouter()
        self.stt_router.set_preferred_engine(stt_cfg.get("engine", "local"))
        self.stt_router.set_local(self._build_local_stt_engine(stt_cfg))

        cloud = OpenAIWhisperEngine(
            api_key=stt_cfg["cloud"].get("api_key", ""),
            language=stt_cfg["cloud"].get("language", "auto"),
            base_url=_normalize_url(stt_cfg["cloud"].get("base_url", "")),
            sample_rate=self.settings["audio"]["sample_rate"],
        )
        self.stt_router.set_cloud(cloud)

    def _start_background_stt_preload(self) -> None:
        """Load the local STT model off the UI thread so startup is instant."""
        local_engine = self.stt_router._local_engine
        if local_engine is None or not isinstance(
            local_engine, (WhisperLocalEngine, SenseVoiceLocalEngine)
        ):
            return
        if local_engine.is_ready_nonblocking:
            return

        def _worker(engine) -> None:
            ok = engine.preload()
            try:
                self.stt_ready_signal.emit(ok, engine.name)
            except RuntimeError:
                pass  # MainWindow already destroyed (e.g. short-lived test)

        threading.Thread(
            target=_worker,
            args=(local_engine,),
            name="stt-preload",
            daemon=True,
        ).start()

    def _on_stt_ready(self, ok: bool, engine_name: str) -> None:
        """Update UI once background local Whisper preload completes."""
        if ok:
            self._emit_transcript(f"本地STT: ✓ 已就绪 ({engine_name})", "系统")
        else:
            self._emit_transcript(
                f"本地STT: ✗ 加载失败 ({engine_name})，请检查网络或 HF 镜像设置",
                "系统",
            )
        self._update_status_bar()

    def _init_llm(self) -> None:
        """Initialize LLM client router with all providers."""
        llm_cfg = self.settings["llm"]
        self.llm_router = LLMRouter()

        claude = ClaudeClient(
            api_key=llm_cfg["claude"].get("api_key", ""),
            model=llm_cfg["claude"].get("model", "claude-sonnet-4-5-20250929"),
            base_url=_normalize_url(llm_cfg["claude"].get("base_url", "")),
            max_tokens=llm_cfg["max_tokens"],
            temperature=llm_cfg["temperature"],
        )
        self.llm_router.register("claude", claude)

        for key in ("openai", "gemini", "deepseek", "custom"):
            cfg = llm_cfg.get(key, {})
            extra_body = None
            if key == "deepseek" and cfg.get("thinking_disabled", True):
                extra_body = {"thinking": {"type": "disabled"}}
            client = OpenAIClient(
                api_key=cfg.get("api_key", ""),
                model=cfg.get("model", ""),
                base_url=_normalize_url(cfg.get("base_url", "")),
                max_tokens=llm_cfg["max_tokens"],
                temperature=llm_cfg["temperature"],
                extra_body=extra_body,
                provider_label=_PROVIDER_LABELS.get(key, key),
            )
            self.llm_router.register(key, client)

        self.llm_router.set_active(llm_cfg["provider"])
        self.llm_router.set_glossary(getattr(self, "_llm_glossary", ""))

    def _init_hotkeys(self) -> None:
        self.hotkey_handler = HotkeyHandler()
        self._register_all_hotkeys()

    def _register_all_hotkeys(self) -> None:
        """Register primary, boss-key, and mic global hotkeys safely."""
        ui_cfg = self.settings["ui"]
        self.hotkey_handler.unregister()
        primary_hk = (ui_cfg.get("hotkey", "ctrl+shift+a") or "").strip()
        self.hotkey_handler.set_hotkey(primary_hk)
        # Emit Qt signals from the keyboard hook thread so handlers run on GUI thread
        self.hotkey_handler.register(lambda: self.hotkey_capture_signal.emit())
        # If primary hotkey was configured but did not register (e.g. keyboard
        # unavailable or stubbed out in headless tests), skip extra hooks too.
        if primary_hk and not self.hotkey_handler.is_registered:
            return
        boss_hk = ui_cfg.get("boss_hotkey", "ctrl+shift+h")
        if boss_hk:
            self.hotkey_handler.register_named(
                "boss", boss_hk, lambda: self.hotkey_boss_signal.emit()
            )
        mic_hk = ui_cfg.get("mic_hotkey", "ctrl+shift+m")
        if mic_hk:
            self.hotkey_handler.register_named(
                "mic", mic_hk, lambda: self.hotkey_mic_signal.emit()
            )

    def _init_tray(self) -> None:
        self.tray_icon = TrayIcon()
        self.tray_icon.setup(
            on_show=self._show_from_tray,
            on_quit=self._quit_app,
        )

    def _start_async_loop(self) -> None:
        def run_loop():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._async_loop = loop
            loop.run_forever()

        self._async_thread = threading.Thread(
            target=run_loop, name="llm-asyncio", daemon=True
        )
        self._async_thread.start()

    def _log_startup_info(self) -> None:
        """Log system/device info to transcript after UI is ready (non-blocking)."""
        devices = AudioCapture.list_devices()
        self._emit_transcript(f"发现 {len(devices)} 个音频设备", "系统")
        for d in devices:
            if d["inputs"] > 0:
                self._emit_transcript(
                    f"  输入设备 [{d['id']}]: {d['name']}", "系统"
                )

        local_engine = self.stt_router._local_engine
        cloud_engine = self.stt_router._cloud_engine
        local_ready = local_engine.is_ready_nonblocking if local_engine else False
        cloud_ok = cloud_engine.is_available() if cloud_engine else False
        self._emit_transcript(
            f"本地STT: {'✓ 已就绪' if local_ready else '⏳ 后台加载中...'} "
            f"(优先引擎: {self.stt_router.preferred_engine})",
            "系统",
        )
        self._emit_transcript(
            f"云端STT: {'✓ 已配置' if cloud_ok else '✗ 未配置API Key'}",
            "系统",
        )
        self._emit_transcript(
            f"LLM: {self.llm_router.active_name} "
            f"(流式: {'开' if self.settings['llm'].get('streaming', True) else '关'}, "
            f"记忆: {self.settings['llm'].get('history_turns', 5)}轮)",
            "系统",
        )
        self._emit_transcript(
            f"VAD引擎: {self.vad.engine_name} | 灵敏度: {self.settings['audio']['vad_sensitivity']} "
            f"| 断句静音: {self.settings['audio']['silence_timeout']:.2f}s",
            "系统",
        )

        mic_id = self._resolve_mic_device_id()
        if mic_id is None:
            self._emit_transcript(
                "麦克风: 未找到可用设备（请在设置中选择）", "系统"
            )
        else:
            self._emit_transcript(
                f"麦克风: [{mic_id}] {AudioCapture.get_device_name(mic_id)}", "系统"
            )

    # ── UI Setup ────────────────────────────────────────────────

    def _setup_ui(self) -> None:
        self.setWindowTitle(tr("app_title", self.lang))
        self.setMinimumSize(1000, 650)

        if self.settings["ui"]["always_on_top"]:
            self.setWindowFlags(
                self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint
            )

        opacity = max(50, min(100, int(self.settings["ui"].get("window_opacity", 100))))
        self.setWindowOpacity(opacity / 100.0)

        self._create_menu_bar()

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(2)

        self.profile_panel = ProfilePanel(self.lang)
        splitter.addWidget(self.profile_panel)

        self.answer_panel = AnswerPanel(self.lang)
        self.answer_panel.set_output_device(
            self.settings["audio"].get("output_device_id") or None,
            self.settings["audio"].get("output_device_name") or "",
        )
        self.answer_panel.set_stealth_state(
            bool(self.settings["ui"].get("stealth_mode", True))
        )
        self.answer_panel.set_auto_mode(self._auto_mode)
        self.answer_panel.set_mic_hotkey_hint(
            self.settings["ui"].get("mic_hotkey", "ctrl+shift+m")
        )
        self.answer_panel.set_answer_language(
            self.settings["llm"].get("answer_language", "auto")
        )
        self.answer_panel.set_stt_backend(
            self.settings["stt"]["local"].get("backend", "whisper")
        )
        splitter.addWidget(self.answer_panel)

        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        main_layout.addWidget(splitter)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self._update_status_bar()

    def _create_menu_bar(self) -> None:
        menubar = self.menuBar()
        file_menu = menubar.addMenu(tr("file", self.lang))
        settings_action = QAction(tr("settings", self.lang), self)
        settings_action.triggered.connect(self._open_settings)
        file_menu.addAction(settings_action)
        file_menu.addSeparator()

        quit_action = QAction(tr("quit", self.lang), self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self._quit_app)
        file_menu.addAction(quit_action)

    def _update_status_bar(self) -> None:
        if self._audio_state == AUDIO_MIC:
            audio_state = "● 麦克风"
        elif self.audio_capture.is_running:
            audio_state = "● 系统音频"
        else:
            audio_state = "○"

        stealth_tag = "🛡️隐身" if self.settings["ui"].get("stealth_mode", True) else "👁可见"
        boss_hk = self.settings["ui"].get("boss_hotkey", "ctrl+shift+h")
        self.status_bar.showMessage(
            f"{tr('status_audio', self.lang)}: {audio_state}  |  "
            f"{tr('status_stt', self.lang)}: {self.stt_router.active_engine_name}  |  "
            f"{tr('status_llm', self.lang)}: {self.llm_router.active_name}  |  "
            f"{stealth_tag}  |  "
            f"捕获:{self.hotkey_handler.current_hotkey} 老板键:{boss_hk}"
        )
        self.status_bar.setToolTip(
            f"当前采集方式: {self.audio_capture.route_description or '未采集'}"
        )

    def _setup_timers(self) -> None:
        """Create long-lived timers once (never leaked across start/stop)."""
        self._vad_timer = QTimer(self)
        self._vad_timer.timeout.connect(self._vad_poll)

        self._energy_log_timer = QTimer(self)
        self._energy_log_timer.timeout.connect(self._log_energy)

        self._mic_preview_timer = QTimer(self)
        self._mic_preview_timer.timeout.connect(self._mic_preview_poll)

        self._mic_stop_timer = QTimer(self)
        self._mic_stop_timer.setSingleShot(True)
        self._mic_stop_timer.timeout.connect(self._on_mic_max_duration)

        self._mic_elapsed_timer = QTimer(self)
        self._mic_elapsed_timer.timeout.connect(self._update_mic_elapsed_label)

    def _connect_signals(self) -> None:
        """Connect cross-thread and UI signals."""
        self.status_signal.connect(self.answer_panel.set_status)
        self.question_signal.connect(self.answer_panel.set_question)
        self.answer_signal.connect(self.answer_panel.set_answer)
        self.answer_stream_start_signal.connect(self._on_ui_stream_start)
        self.answer_stream_chunk_signal.connect(self._on_ui_stream_chunk)
        self.answer_stream_done_signal.connect(self._on_ui_stream_done)
        self.audio_level_signal.connect(self.answer_panel.set_audio_level)
        self.transcript_signal.connect(self.answer_panel.append_transcript)
        self.stt_ready_signal.connect(self._on_stt_ready)
        self.audio_disconnected_signal.connect(self._on_audio_disconnected)

        # Hotkey signals (GUI thread)
        self.hotkey_capture_signal.connect(self._on_hotkey_triggered)
        self.hotkey_boss_signal.connect(self._toggle_window_visibility)
        self.hotkey_mic_signal.connect(self.toggle_mic_capture)

        # Panel events
        self.answer_panel.toggle_listening.connect(self.toggle_listening)
        self.answer_panel.toggle_mic.connect(self.toggle_mic_capture)
        self.answer_panel.output_device_changed.connect(self._on_output_device_changed)
        self.answer_panel.stealth_toggled.connect(self._on_stealth_toggled)
        self.answer_panel.auto_mode_toggled.connect(self._on_auto_mode_toggled)
        self.answer_panel.answer_language_changed.connect(self._on_answer_language_changed)
        self.answer_panel.stt_backend_changed.connect(self._on_stt_backend_changed)
        self.answer_panel.regenerate_requested.connect(self._on_manual_question_submit)
        self.answer_panel.new_session_requested.connect(self._on_new_interview_session)
        self.profile_panel.hotwords_changed.connect(lambda _: self._sync_stt_hotwords())

    def _emit_transcript(self, text: str, tag: str = "") -> None:
        """Emit a transcript log entry (thread-safe)."""
        self.transcript_signal.emit(text, tag)

    # ── Stealth & Visibility ────────────────────────────────────

    def _apply_stealth_mode(self) -> None:
        enabled = bool(self.settings["ui"].get("stealth_mode", True))
        apply_window_stealth(self, enabled)

    def _on_stealth_toggled(self, enabled: bool) -> None:
        self.settings["ui"]["stealth_mode"] = enabled
        self._apply_stealth_mode()
        self._update_status_bar()
        try:
            save_settings(self.settings)
        except Exception as e:
            logger.warning(f"Could not save stealth setting: {e}")
        self._emit_transcript(
            "防共享屏幕隐身已开启（共享屏幕/截屏不可见）"
            if enabled
            else "防共享屏幕隐身已关闭（窗口正常可见）",
            "隐私",
        )

    def _toggle_window_visibility(self) -> None:
        """Boss key: hide or bring back the assistant window instantly."""
        if self.isVisible() and not self.isMinimized():
            self.hide()
        else:
            self.showNormal()
            self.activateWindow()
            self.raise_()
            self._apply_stealth_mode()

    def _on_auto_mode_toggled(self, enabled: bool) -> None:
        """One-click toggle between automatic and manual LLM trigger modes."""
        self._auto_mode = enabled
        self.settings["ui"]["auto_mode"] = enabled
        try:
            save_settings(self.settings)
        except Exception as e:
            logger.warning(f"Could not save auto_mode setting: {e}")
        self._emit_transcript(
            "已切换为「自动模式」（检测到提问结束自动生成回答）"
            if enabled
            else "已切换为「手动模式」（仅转写，按 Ctrl+Enter 或捕获快捷键才生成回答）",
            "系统",
        )

    def _sync_stt_hotwords(self) -> None:
        """Synthesize Whisper hotwords, natural-language prompt, correction
        rules, and LLM glossary from profile/JD, domain packs, and custom terms.
        """
        local_cfg = self.settings["stt"]["local"]
        custom = (local_cfg.get("custom_hotwords", "") or "").strip()
        correction_raw = (local_cfg.get("correction_rules", "") or "").strip()
        domain_packs = local_cfg.get("domain_packs", DEFAULT_DOMAIN_PACKS)
        stt_lang = (local_cfg.get("language", "zh") or "auto").lower()

        hints = build_stt_hints(
            custom_hotwords=custom,
            profile_hotwords=self.profile_panel.get_hotwords(),
            domain_packs=domain_packs,
            correction_rules=correction_raw,
            stt_language=stt_lang,
            position=self.profile_panel.get_desired_position(),
        )
        self.stt_router.set_hotwords(hints.hotwords)
        self.stt_router.set_initial_prompt(hints.initial_prompt)
        self.stt_router.set_default_language(stt_lang)
        self.stt_router.set_correction_rules(parse_correction_rules(correction_raw))
        self._llm_glossary = hints.llm_glossary
        self.llm_router.set_glossary(self._llm_glossary)

    def _on_stt_backend_changed(self, backend: str) -> None:
        """One-click switch between local Whisper (GPU/CPU) and SenseVoice."""
        backend = (backend or "whisper").lower()
        current = (
            self.settings["stt"]["local"].get("backend", "whisper") or "whisper"
        ).lower()
        if backend == current:
            return
        self.settings["stt"]["local"]["backend"] = backend
        try:
            save_settings(self.settings)
        except Exception as e:
            logger.warning(f"Could not save STT backend setting: {e}")

        old_local = self.stt_router._local_engine
        if hasattr(old_local, "unload"):
            try:
                old_local.unload()
            except Exception:
                pass
        new_local = self._build_local_stt_engine(self.settings["stt"])
        self.stt_router.set_local(new_local)
        self._sync_stt_hotwords()
        self._update_status_bar()
        label = (
            "SenseVoice（阿里中英混说极速引擎）"
            if backend == "sensevoice"
            else f"Whisper-{self.settings['stt']['local'].get('model_size', 'large-v3-turbo')}"
        )
        self._emit_transcript(f"正在切换本地识别引擎 → {label}（后台加载中）...", "STT")
        self._start_background_stt_preload()

    def _on_answer_language_changed(self, lang_code: str) -> None:
        self.settings["llm"]["answer_language"] = lang_code or "auto"
        try:
            save_settings(self.settings)
        except Exception as e:
            logger.warning(f"Could not save answer language: {e}")
        label = "自动跟随面试官" if lang_code == "auto" else lang_code
        self._emit_transcript(f"回答语言已设为: {label}", "LLM")

    def _on_new_interview_session(self) -> None:
        """Clear conversation history and merge context for a fresh interview."""
        with self._history_lock:
            self._conversation_history.clear()
        with self._context_lock:
            self._system_context_parts.clear()
        self._system_language = "auto"
        self.question_signal.emit("")
        self._emit_transcript("已开启新面试会话（多轮记忆与上下文已清空）", "系统")

    # ── Core Logic ──────────────────────────────────────────────

    def toggle_listening(self) -> None:
        """Start or stop audio capture."""
        if self.audio_capture.is_running:
            self._stop_listening()
        else:
            self._start_listening()

    def _start_listening(self) -> None:
        """Start audio capture and VAD processing."""
        try:
            self.vad.reset()
            self.audio_capture.clear_buffer()
            self._streaming_question = ""
            self._last_valid_question = ""
            self._stt_generation += 1
            self._last_preview_cursor = self.audio_capture.write_cursor_state
            self.question_signal.emit("")

            with self._context_lock:
                self._system_context_parts = []
                self._context_pending = 0
            self._system_language = "auto"

            route = self.audio_capture.start_system_audio()
            if self.audio_capture.output_endpoint_fell_back:
                self._emit_transcript(
                    "⚠ 指定的播放设备当前不可用，已回退到系统默认播放设备", "音频"
                )
            self._emit_transcript(f"系统音频采集方式: {route}", "音频")

            self._audio_state = AUDIO_SYSTEM
            self.answer_panel.set_listening_state(True)
            self.answer_panel.set_mic_state(False)
            self.status_signal.emit(tr("listening", self.lang), "#4CAF50")
            self._update_status_bar()
            self._emit_transcript("开始监听系统音频", "音频")

            self._vad_timer.start(self._vad_poll_ms)
            self._energy_log_timer.start(2000)
            self._cont_stt_counter = 0
            self._last_preview_speech_samples = 0

            # Pre-warm HTTPS/TLS socket to active LLM host (0 tokens, 0 cost)
            if self._async_loop and not self._async_loop.is_closed():
                asyncio.run_coroutine_threadsafe(
                    self.llm_router.warm_up(), self._async_loop
                )

            logger.info(f"Listening started ({route})")
        except Exception as e:
            logger.error(f"Failed to start listening: {e}")
            self._emit_transcript("启动失败：所有系统音频采集方式都不可用", "错误")
            self._emit_transcript(f"  {e}", "错误")
            self._emit_transcript(
                "  提示：若正在使用 Zoom/Teams，请确认会议软件未独占音频设备；"
                "也可在「设置 → 音频」中选择其他采集设备",
                "错误",
            )
            self.status_signal.emit("启动失败", "#F44336")
            self._audio_state = AUDIO_IDLE
            self.answer_panel.set_listening_state(False)
            self._update_status_bar()

    def _stop_listening(self) -> None:
        """Stop audio capture for whichever source is active."""
        self._vad_timer.stop()
        self._energy_log_timer.stop()
        self._mic_preview_timer.stop()
        self._mic_stop_timer.stop()
        self._mic_elapsed_timer.stop()

        if self._audio_state == AUDIO_MIC:
            self.audio_capture.end_recording()
            self._emit_transcript("已取消麦克风录音", "麦克风")
        elif self._audio_state == AUDIO_SYSTEM:
            segment = self.vad.flush()
            if segment:
                self._on_speech_segment(segment)

        self.audio_capture.stop()
        self._audio_state = AUDIO_IDLE
        self.answer_panel.set_listening_state(False)
        self.answer_panel.set_mic_state(False)
        self.answer_panel.set_mic_enabled(False)
        self.status_signal.emit(tr("paused", self.lang), "#888")
        self._update_status_bar()
        self._emit_transcript("停止监听", "音频")
        logger.info("Listening stopped")

    def _on_audio_disconnected(self, reason: str) -> None:
        """Handle unexpected WASAPI loopback loss (e.g. headset unplug/HFP)."""
        if self._audio_state != AUDIO_SYSTEM:
            return
        logger.warning(f"System audio loopback disconnected: {reason}")
        self._emit_transcript(
            f"⚠ 系统音频采集意外中断 ({reason})，正在尝试自动重连...", "音频"
        )
        self._restart_system_capture()

    # ── Capture device selection ────────────────────────────────

    def _on_output_device_changed(self, endpoint_id, name: str) -> None:
        """The user picked a different playback device in the main window."""
        self._apply_output_device(endpoint_id, name)

    def _apply_output_device(self, endpoint_id, name: str = "") -> None:
        """Persist the chosen capture device and apply it immediately."""
        endpoint_id = endpoint_id or None
        self.settings["audio"]["output_device_id"] = endpoint_id
        self.settings["audio"]["output_device_name"] = name or ""
        try:
            save_settings(self.settings)
        except Exception as e:
            logger.error(f"Could not save the capture device setting: {e}")
            self._emit_transcript(
                f"⚠ 采集设备设置未能写入配置文件（本次仍然生效）: {e}", "错误"
            )

        self.audio_capture.output_endpoint_id = endpoint_id
        self.answer_panel.set_output_device(endpoint_id, name)

        if self._audio_state == AUDIO_SYSTEM:
            self._restart_system_capture()
        else:
            self._emit_transcript(
                f"采集设备已设为: {name or '自动（跟随系统默认播放设备）'}"
                "（下次开始监听时生效）",
                "音频",
            )

    def _restart_system_capture(self) -> None:
        """Re-open system capture so a device change/recovery takes effect."""
        self._emit_transcript("正在切换采集设备...", "音频")
        try:
            self.audio_capture.stop()
            self.audio_capture.clear_buffer()
            self.vad.reset()
            self._last_preview_cursor = self.audio_capture.write_cursor_state

            route = self.audio_capture.start_system_audio()
            if self.audio_capture.output_endpoint_fell_back:
                self._emit_transcript(
                    "⚠ 指定的播放设备当前不可用，已回退到系统默认播放设备", "音频"
                )
            self._emit_transcript(f"采集设备已切换: {route}", "音频")
            self.status_signal.emit(tr("listening", self.lang), "#4CAF50")
            logger.info(f"Capture device switched: {route}")
        except Exception as e:
            logger.error(f"Failed to switch the capture device: {e}")
            self._emit_transcript(f"切换采集设备失败: {e}", "错误")
            self._vad_timer.stop()
            self._energy_log_timer.stop()
            self._audio_state = AUDIO_IDLE
            self.answer_panel.set_listening_state(False)
            self.status_signal.emit("切换失败", "#F44336")
        self._update_status_bar()

    def _vad_poll(self) -> None:
        """Drain strictly new audio samples to VAD and trigger bounded preview."""
        if not self.audio_capture.is_running:
            return

        new_audio = self.audio_capture.drain_new_audio()
        if len(new_audio) > 0:
            # Segments are dispatched solely via the VAD segment callback.
            self.vad.process_audio(new_audio)
        elif (
            self._audio_state == AUDIO_SYSTEM
            and self.audio_capture._backend == "wasapi_loopback"
            and self.vad.is_speaking
        ):
            # WASAPI loopback legitimately stops delivering packets when the
            # render endpoint goes idle. Feed one Silero frame (512 samples =
            # 32ms at 16kHz) per poll so an in-progress utterance finishes right
            # on silence_timeout instead of hanging.
            silence_samples = max(
                int(self.audio_capture.get_sample_rate() * (self._vad_poll_ms / 1000.0)),
                512 if isinstance(self.vad, SileroVAD) else 320,
            )
            self.vad.process_audio(np.zeros(silence_samples, dtype=np.float32))

        if not self.vad.is_speaking:
            self._last_preview_speech_samples = 0
            return

        self._cont_stt_counter += 1
        if self._cont_stt_counter >= self._cont_stt_interval:
            self._cont_stt_counter = 0
            self._run_continuous_stt()

    def _log_energy(self) -> None:
        """Periodically log audio energy and VAD state to transcript."""
        if not self.audio_capture.is_running:
            return
        audio = self.audio_capture.get_recent_audio(0.5)
        if len(audio) == 0:
            return
        rms = float(np.sqrt(np.mean(audio ** 2)))
        threshold = self.vad.threshold
        speaking = "🔊" if self.vad.is_speaking else "🔇"

        if isinstance(self.vad, SileroVAD):
            self._emit_transcript(
                f"{speaking} RMS={rms:.4f} 语音概率={self.vad.last_speech_prob:.2f} 阈值={threshold:.2f}",
                "电频",
            )
        else:
            nf = self.vad.noise_floor
            self._emit_transcript(
                f"{speaking} RMS={rms:.4f} 噪声基准={nf:.5f} 阈值={threshold:.5f}",
                "电频",
            )

    def _try_acquire_preview_slot(self) -> bool:
        with self._preview_lock:
            if self._preview_in_flight:
                return False
            self._preview_in_flight = True
            return True

    def _release_preview_slot(self) -> None:
        with self._preview_lock:
            self._preview_in_flight = False

    def _run_continuous_stt(self) -> None:
        """Run fast local-only live captioning strictly on the current active
        utterance (~300ms cadence, never drags previous answered questions).
        """
        if not self.vad.is_speaking:
            return

        sr = max(1, self.audio_capture.get_sample_rate())
        audio = self.vad.get_current_speech_audio(max_seconds=10.0)
        if len(audio) == 0:
            return

        duration = len(audio) / sr
        if duration < 0.4:
            return

        # Skip if fewer than ~120ms of new utterance audio arrived since last pass
        if len(audio) <= self._last_preview_speech_samples + int(sr * 0.12):
            return

        if not self._try_acquire_preview_slot():
            return  # Previous preview still running; skip to avoid pile-up

        self._last_preview_speech_samples = len(audio)
        self._stt_generation += 1
        gen = self._stt_generation

        threading.Thread(
            target=self._continuous_stt_task,
            args=(audio, gen),
            daemon=True,
        ).start()

    def _continuous_stt_task(self, audio: np.ndarray, generation: int) -> None:
        """Background live preview; single-flight and local-only (zero cloud cost)."""
        try:
            text = self.stt_router.transcribe_preview(audio)
            if generation < self._stt_generation:
                return
            if text.strip():
                self._streaming_question = text
                self._last_valid_question = text
                self.question_signal.emit(text)
                self._emit_transcript(f"实时: {text}", "STT")
        except Exception as e:
            logger.debug(f"Continuous STT error: {e}")
        finally:
            self._release_preview_slot()

    def _on_speech_segment(
        self, segment: SpeechSegment, *, force_answer: bool = False
    ) -> None:
        """Handle a completed speech segment from VAD or manual hotkey."""
        sample_rate = self.audio_capture.get_sample_rate()
        duration = len(segment.audio) / max(1, sample_rate)
        self._emit_transcript(f"检测到语音片段 ({duration:.1f}秒)", "VAD")
        logger.info(
            f"Speech segment: {segment.start_time:.1f}s - {segment.end_time:.1f}s "
            f"({duration:.1f}s)"
        )

        kwargs = {"force_answer": True} if force_answer else {}
        threading.Thread(
            target=self._process_segment,
            args=(segment,),
            kwargs=kwargs,
            daemon=True,
        ).start()

    def _process_segment(
        self, segment: SpeechSegment, force_answer: bool = False
    ) -> None:
        """Transcribe one finished segment, then answer it if auto_mode/forced."""
        try:
            self.status_signal.emit(tr("recognizing", self.lang), "#F9A825")
            self._emit_transcript("正在识别语音...", "STT")

            question, detected_lang = self.stt_router.transcribe_with_language(
                segment.audio
            )

            if not question.strip():
                self._emit_transcript("识别结果为空（可能是静音或噪音）", "STT")
                self._refresh_status_label()
                return

            # Invalidate any in-flight preview so it cannot overwrite final text
            self._stt_generation += 1
            latency_ms = self.stt_router.last_latency_ms
            lat_tag = f" ({latency_ms:.0f}ms)" if latency_ms > 0 else ""
            self._emit_transcript(f"识别结果{lat_tag}: {question}", "STT")
            self.question_signal.emit(question)
            logger.info(f"Question recognized: {question}")

            self._append_system_context(question)

            if detected_lang and detected_lang != "auto":
                self._system_language = detected_lang
                self._emit_transcript(f"检测到语言: {detected_lang}", "LLM")

            # Respect auto_mode setting unless explicitly triggered (hotkey)
            if not self._auto_mode and not force_answer:
                self._emit_transcript(
                    "（手动模式：已更新问题框，按 Ctrl+Enter 或快捷键生成回答）",
                    "LLM",
                )
                self._refresh_status_label()
                return

            if not self._begin_llm():
                self._emit_transcript(
                    "(已并入上下文；上一个回答仍在生成，跳过单独生成)", "LLM"
                )
                self._refresh_status_label()
                return

            try:
                answer_lang = self._resolve_answer_language(detected_lang)
                self._request_answer(question, answer_lang)
            finally:
                self._end_llm()

        except Exception as e:
            logger.error(f"Segment processing error: {e}")
            self._emit_transcript(f"处理失败: {e}", "错误")
            self.status_signal.emit(f"错误: {e}", "#F44336")

    def _on_manual_question_submit(self, question: str) -> None:
        """User edited or typed a question and clicked Regenerate / Ctrl+Enter."""
        question = question.strip()
        if not question:
            return
        self._stt_generation += 1
        self._emit_transcript(f"手动提交问题: {question}", "LLM")

        def _worker() -> None:
            if not self._acquire_llm_slot(timeout=30.0):
                self._emit_transcript("上一个回答仍未完成，请稍后重试", "LLM")
                return
            try:
                lang = self._resolve_answer_language(self._system_language)
                self._request_answer(question, lang)
            finally:
                self._end_llm()

        threading.Thread(target=_worker, daemon=True).start()

    # ── LLM request slot & streaming ────────────────────────────

    def _resolve_answer_language(self, detected_lang: str) -> str:
        """Return manually locked answer language or fall back to STT language."""
        configured = self.settings["llm"].get("answer_language", "auto")
        if configured and configured != "auto":
            return configured
        if detected_lang and detected_lang != "auto":
            return detected_lang
        if self._system_language and self._system_language != "auto":
            return self._system_language
        return self.lang or "zh"

    def _begin_llm(self) -> bool:
        """Claim the LLM slot. False when a request is already running."""
        with self._llm_lock:
            if self._processing:
                return False
            self._processing = True
            return True

    def _end_llm(self) -> None:
        with self._llm_lock:
            self._processing = False

    def _acquire_llm_slot(self, timeout: float = 30.0) -> bool:
        """Atomically wait for and claim the LLM slot (never double-claims)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._begin_llm():
                return True
            time.sleep(0.05)
        logger.warning("Timed out waiting for the previous LLM request")
        return False

    def _snapshot_history(self) -> list[dict[str, str]]:
        max_turns = int(self.settings["llm"].get("history_turns", 5))
        if max_turns <= 0:
            return []
        with self._history_lock:
            return list(self._conversation_history[-(max_turns * 2):])

    def _record_history(self, user_prompt: str, answer: str) -> None:
        max_turns = int(self.settings["llm"].get("history_turns", 5))
        if max_turns <= 0:
            return
        if not answer.strip() or answer.startswith(("错误", "生成回答")):
            return
        with self._history_lock:
            self._conversation_history.append({"role": "user", "content": user_prompt})
            self._conversation_history.append({"role": "assistant", "content": answer})
            if len(self._conversation_history) > max_turns * 2:
                self._conversation_history = self._conversation_history[-(max_turns * 2):]

    def _request_answer(
        self,
        question: str,
        language: str,
        user_message: Optional[str] = None,
        display_question: Optional[str] = None,
    ) -> None:
        """Ask the LLM for one answer (streaming when enabled) and display it."""
        self._llm_generation += 1
        generation = self._llm_generation
        q_label = display_question or question

        self.status_signal.emit(tr("generating", self.lang), "#2196F3")
        self._emit_transcript("正在生成回答...", "LLM")

        # Thread-safe snapshots (never touches Qt widgets from worker thread)
        profile_text = self.profile_panel.get_profile_text()
        job_description = self.profile_panel.get_job_description()
        history = self._snapshot_history()
        use_streaming = bool(self.settings["llm"].get("streaming", True))

        stream_started = {"yes": False}

        def _on_chunk(delta: str) -> None:
            if generation < self._llm_generation:
                return
            if not stream_started["yes"]:
                stream_started["yes"] = True
                self.answer_stream_start_signal.emit(generation, q_label)
            self.answer_stream_chunk_signal.emit(generation, delta)

        answer = self._run_async_llm(
            question,
            profile_text,
            language,
            user_message,
            history=history,
            job_description=job_description,
            on_chunk=_on_chunk if use_streaming else None,
        )

        if generation < self._llm_generation:
            logger.info("Discarding stale answer (a newer request started)")
            self._emit_transcript("(已丢弃过期的回答)", "LLM")
            return

        self.answer_stream_done_signal.emit(generation, q_label, answer)

        sent_prompt = user_message or build_user_message(question)
        self._record_history(sent_prompt, answer)

        if answer.startswith("错误"):
            self._emit_transcript(f"❌ {answer}", "LLM")
        else:
            self._emit_transcript(f"AI回答 ({len(answer)}字): {answer[:80]}...", "LLM")
        self._refresh_status_label()

    def _on_ui_stream_start(self, generation: int, question: str) -> None:
        if generation < self._llm_generation:
            return
        self._active_stream_generation = generation
        self.answer_panel.begin_streaming_answer(question)

    def _on_ui_stream_chunk(self, generation: int, delta: str) -> None:
        if generation != self._active_stream_generation:
            return
        self.answer_panel.append_answer_chunk(delta)

    def _on_ui_stream_done(self, generation: int, question: str, answer: str) -> None:
        if generation < self._llm_generation:
            return
        self.answer_panel.finalize_answer(answer, question=question)

    def _refresh_status_label(self) -> None:
        """Show the status that matches the currently active audio source."""
        if self._audio_state == AUDIO_MIC:
            self._update_mic_elapsed_label()
        elif self._audio_state == AUDIO_SYSTEM:
            self.status_signal.emit(tr("listening", self.lang), "#4CAF50")
        else:
            self.status_signal.emit(tr("paused", self.lang), "#888")

    def _run_async_llm(
        self,
        question: str,
        profile_text: str,
        language: str = "zh",
        user_message: Optional[str] = None,
        *,
        history: Optional[list[dict[str, str]]] = None,
        job_description: str = "",
        on_chunk=None,
    ) -> str:
        """Run the async LLM call from a sync worker thread."""
        if self._async_loop is None:
            self._emit_transcript("异步事件循环未启动", "错误")
            return "错误：异步事件循环未启动"

        future = asyncio.run_coroutine_threadsafe(
            self.llm_router.generate_answer_ex(
                question,
                profile_text,
                language,
                user_message,
                history=history,
                job_description=job_description,
                on_chunk=on_chunk,
            ),
            self._async_loop,
        )
        try:
            return future.result(timeout=60)
        except Exception as e:
            future.cancel()
            logger.error(f"LLM future error: {e}")
            self._emit_transcript(f"LLM调用失败: {e}", "错误")
            return f"生成回答超时或失败: {e}"

    def _on_hotkey_triggered(self) -> None:
        """Handle global hotkey press - instant early-trigger / manual capture."""
        if self._audio_state != AUDIO_SYSTEM:
            self._emit_transcript("请先点击「开始监听」", "系统")
            return

        sr = max(1, self.audio_capture.get_sample_rate())
        if self.vad.is_speaking:
            logger.info("Hotkey triggered - instant flush of current utterance")
            self._emit_transcript("快捷键抢答 - 立即截断当前语句并发送", "系统")
            segment = self.vad.flush()
            if segment is None:
                audio = self.vad.get_current_speech_audio(max_seconds=15.0)
                if len(audio) > 0:
                    segment = SpeechSegment(
                        audio=audio,
                        start_time=0,
                        end_time=len(audio) / sr,
                    )
            if segment is not None and len(segment.audio) > 0:
                self._on_speech_segment(segment, force_answer=True)
                return

        logger.info("Hotkey triggered - manual capture")
        self._emit_transcript("快捷键触发 - 手动捕获最近15秒音频", "系统")

        audio = self.audio_capture.get_recent_audio(15.0)
        segment = SpeechSegment(
            audio=audio,
            start_time=0,
            end_time=len(audio) / sr,
        )
        self._on_speech_segment(segment, force_answer=True)

    # ── Microphone mode ─────────────────────────────────────────

    def toggle_mic_capture(self) -> None:
        """Switch between system-audio capture and microphone capture."""
        if self._audio_state == AUDIO_SYSTEM:
            self._enter_mic_mode()
        elif self._audio_state == AUDIO_MIC:
            self._exit_mic_mode()
        else:
            self._emit_transcript("请先点击「开始监听」", "麦克风")

    def _resolve_mic_device_id(self) -> Optional[int]:
        """Resolve configured microphone safely across PortAudio index shifts."""
        audio_cfg = self.settings["audio"]
        configured = audio_cfg.get("mic_device_id")
        configured_name = audio_cfg.get("mic_device_name", "")
        device_id: Optional[int] = None
        if configured is not None and configured != "":
            try:
                device_id = int(configured)
            except (TypeError, ValueError):
                logger.warning(f"Invalid mic_device_id in settings: {configured!r}")
        return AudioCapture.resolve_microphone_device(device_id, configured_name)

    def _enter_mic_mode(self) -> None:
        """Stop system-audio capture and start recording the microphone."""
        try:
            mic_id = self._resolve_mic_device_id()
            if mic_id is None:
                # Reset checkable button visually so it doesn't stay stuck pink
                self.answer_panel.set_mic_state(False)
                self._emit_transcript(
                    "未找到可用的麦克风设备，请在「设置 → 音频」中选择", "错误"
                )
                self.status_signal.emit("未找到麦克风", "#F44336")
                return

            self._flush_pending_speech_to_context()

            self._vad_timer.stop()
            self._energy_log_timer.stop()
            self.vad.reset()

            self.audio_capture.switch_device(mic_id)
            self.audio_capture.begin_recording()
            self._last_preview_cursor = self.audio_capture.write_cursor_state

            self._audio_state = AUDIO_MIC
            self._mic_preview_counter = 0
            self._mic_preview_timer.start(100)

            max_duration = float(
                self.settings["audio"].get("mic_max_duration", 180.0) or 180.0
            )
            self._mic_max_secs = max_duration
            self._mic_started_at = time.monotonic()
            self._mic_stop_timer.start(int(max_duration * 1000))
            self._mic_elapsed_timer.start(1000)

            device_name = AudioCapture.get_device_name(mic_id)
            self.answer_panel.set_mic_state(True)
            self._update_mic_elapsed_label()
            self._update_status_bar()
            self._emit_transcript(
                f"切换为麦克风录音: [{mic_id}] {device_name} "
                f"（上限 {max_duration:.0f} 秒，再次点击按钮结束发言）",
                "麦克风",
            )
            logger.info(f"Microphone mode entered (device={mic_id})")

        except Exception as e:
            logger.error(f"Failed to enter microphone mode: {e}")
            self._emit_transcript(
                f"切换麦克风失败: {e}（监听已停止，请检查设置后重新开始）", "错误"
            )
            self.status_signal.emit(f"错误: {e}", "#F44336")
            self.audio_capture.stop()
            self._audio_state = AUDIO_IDLE
            self.answer_panel.set_listening_state(False)
            self._update_status_bar()

    def _update_mic_elapsed_label(self) -> None:
        """Show elapsed/max duration while recording microphone (warns near limit)."""
        if self._audio_state != AUDIO_MIC:
            return
        elapsed = max(0, int(time.monotonic() - self._mic_started_at))
        limit = max(1, int(self._mic_max_secs))
        remaining = max(0, limit - elapsed)
        warn = " (即将自动结束)" if remaining <= 15 else ""
        color = "#F9A825" if remaining <= 15 else "#F38BA8"
        self.status_signal.emit(
            f"麦克风录音中 {elapsed // 60:02d}:{elapsed % 60:02d} / "
            f"{limit // 60:02d}:{limit % 60:02d}{warn}",
            color,
        )

    def _exit_mic_mode(self) -> None:
        """Stop the microphone, then merge and ask the LLM immediately."""
        if self._audio_state != AUDIO_MIC:
            return

        self._mic_preview_timer.stop()
        self._mic_stop_timer.stop()
        self._mic_elapsed_timer.stop()

        audio = self.audio_capture.end_recording()
        self.audio_capture.stop()
        self._audio_state = AUDIO_IDLE

        # Fix: reset start_btn as well so it accurately says "开始监听"
        self.answer_panel.set_listening_state(False)
        self.answer_panel.set_mic_state(False)
        self.answer_panel.set_mic_enabled(False)
        self._update_status_bar()

        # Invalidate any still-running live mic preview task
        self._stt_generation += 1

        duration = len(audio) / max(1, self.audio_capture.get_sample_rate())
        logger.info(f"Microphone mode exited ({duration:.1f}s captured)")

        auto_resume = bool(self.settings["audio"].get("mic_auto_resume", False))

        if duration < 0.3:
            self._emit_transcript("麦克风没有采集到有效音频，已取消发送", "麦克风")
            self.status_signal.emit(tr("paused", self.lang), "#888")
            if auto_resume:
                self._resume_system_after_mic()
            return

        self._emit_transcript(
            f"结束麦克风发言（{duration:.1f}秒），立即识别并发送给大模型", "麦克风"
        )
        threading.Thread(
            target=self._process_mic_utterance,
            args=(audio,),
            daemon=True,
        ).start()

        if auto_resume:
            self._resume_system_after_mic()

    def _resume_system_after_mic(self) -> None:
        """Optional auto-resume of system audio after microphone finishes."""
        try:
            self.vad.reset()
            self.audio_capture.clear_buffer()
            self._last_preview_cursor = self.audio_capture.write_cursor_state
            route = self.audio_capture.start_system_audio()
            self._audio_state = AUDIO_SYSTEM
            self.answer_panel.set_listening_state(True)
            self.answer_panel.set_mic_state(False)
            self._vad_timer.start(self._vad_poll_ms)
            self._energy_log_timer.start(2000)
            self._cont_stt_counter = 0
            self._last_preview_speech_samples = 0
            self._update_status_bar()
            self._emit_transcript(f"已自动恢复系统音频监听: {route}", "音频")
        except Exception as e:
            logger.error(f"Auto-resume system audio failed: {e}")
            self._emit_transcript(f"自动恢复监听失败: {e}", "错误")

    def _process_mic_utterance(self, audio: np.ndarray) -> None:
        """Transcribe the microphone recording, merge and request an answer."""
        try:
            self.status_signal.emit(tr("recognizing", self.lang), "#F9A825")
            self._emit_transcript("正在识别我的语音...", "麦克风")

            mic_text, detected_lang = self.stt_router.transcribe_with_language(audio)
            if not mic_text.strip():
                self._emit_transcript("我的语音识别结果为空，已取消发送", "麦克风")
                self._refresh_status_label()
                return

            self._stt_generation += 1
            self._emit_transcript(f"我的语音: {mic_text}", "麦克风")

            self._wait_for_context()
            system_text = self._system_context_text()

            merged = build_user_message_merged(system_text, mic_text)
            display_q = self._compose_question_display(system_text, mic_text)
            self._emit_transcript(f"合并后发送给大模型的内容：\n{merged}", "合并")
            self.question_signal.emit(display_q)

            # Answer language: manual lock > interviewer language > mic language
            raw_lang = (
                self._system_language
                if self._system_language and self._system_language != "auto"
                else detected_lang
            )
            answer_lang = self._resolve_answer_language(raw_lang)
            if answer_lang and answer_lang != detected_lang:
                self._emit_transcript(
                    f"回答语言沿用: {answer_lang}", "LLM"
                )

            if not self._acquire_llm_slot(timeout=30.0):
                self._emit_transcript("等待上一条大模型响应超时，请点击重新生成", "错误")
                self._refresh_status_label()
                return

            try:
                self._request_answer(
                    mic_text,
                    answer_lang,
                    user_message=merged,
                    display_question=display_q,
                )
            finally:
                self._end_llm()

            with self._context_lock:
                self._system_context_parts = []

        except Exception as e:
            logger.error(f"Microphone utterance processing error: {e}")
            self._emit_transcript(f"处理麦克风语音失败: {e}", "错误")
            self.status_signal.emit(f"错误: {e}", "#F44336")

    def _on_mic_max_duration(self) -> None:
        """Safety cap: end the microphone utterance automatically."""
        if self._audio_state == AUDIO_MIC:
            self._emit_transcript("达到麦克风最长发言时间，自动结束发言", "麦克风")
            self._exit_mic_mode()

    def _mic_preview_poll(self) -> None:
        """Drive the live preview of the user's own voice."""
        if self._audio_state != AUDIO_MIC:
            return

        self._mic_preview_counter += 1
        if self._mic_preview_counter < self._cont_stt_interval:
            return
        self._mic_preview_counter = 0
        self._run_mic_preview_stt()

    def _run_mic_preview_stt(self) -> None:
        """Show live text for the microphone audio (local-only, never triggers LLM)."""
        cursor = self.audio_capture.write_cursor_state
        if cursor == self._last_preview_cursor:
            return

        sample_rate = self.audio_capture.get_sample_rate()
        audio = self.audio_capture.get_recent_audio(12.0)
        if len(audio) / max(1, sample_rate) < 1.0:
            return
        if float(np.sqrt(np.mean(audio ** 2))) < 0.0005:
            return

        if not self._try_acquire_preview_slot():
            return

        self._last_preview_cursor = cursor
        self._stt_generation += 1
        generation = self._stt_generation
        threading.Thread(
            target=self._mic_preview_task,
            args=(audio, generation),
            daemon=True,
        ).start()

    def _mic_preview_task(self, audio: np.ndarray, generation: int) -> None:
        """Background live preview; stale generations are discarded."""
        try:
            text = self.stt_router.transcribe_preview(audio)
            if generation < self._stt_generation:
                return
            if text.strip():
                self._last_valid_question = text
                self.question_signal.emit(text)
                self._emit_transcript(f"实时(麦克风): {text}", "麦克风")
        except Exception as e:
            logger.debug(f"Microphone preview STT error: {e}")
        finally:
            self._release_preview_slot()

    # ── System-audio context buffer (rolling cap for merging) ───

    def _append_system_context(self, text: str, source: str = "系统音频") -> None:
        """Add recognised system audio to the bounded merge context."""
        text = text.strip()
        if not text:
            return
        with self._context_lock:
            if self._system_context_parts and self._system_context_parts[-1] == text:
                return
            self._system_context_parts.append(text)
            # Bound context to recent utterances so long interviews never
            # blow up the merged prompt
            if len(self._system_context_parts) > _MAX_CONTEXT_PARTS:
                self._system_context_parts = self._system_context_parts[-_MAX_CONTEXT_PARTS:]
            while (
                len(self._system_context_parts) > 1
                and sum(len(p) for p in self._system_context_parts) > _MAX_CONTEXT_CHARS
            ):
                self._system_context_parts.pop(0)
        logger.debug(f"[Context +{source}] {text[:80]}")

    def _system_context_text(self) -> str:
        """Recent system audio context queued for merging."""
        with self._context_lock:
            return "\n".join(self._system_context_parts)

    def _flush_pending_speech_to_context(self) -> None:
        """Transcribe speech that was still in progress when leaving system mode."""
        segment = self.vad.flush()
        if segment is None or len(segment.audio) == 0:
            return

        with self._context_lock:
            self._context_pending += 1

        threading.Thread(
            target=self._flush_pending_task,
            args=(segment,),
            daemon=True,
        ).start()

    def _flush_pending_task(self, segment: SpeechSegment) -> None:
        try:
            text, detected_lang = self.stt_router.transcribe_with_language(segment.audio)
            if detected_lang and detected_lang != "auto" and self._system_language == "auto":
                self._system_language = detected_lang
            if text.strip():
                self._append_system_context(text, source="系统音频(未说完)")
                self._emit_transcript(f"补入面试官未说完的内容: {text}", "合并")
        except Exception as e:
            logger.warning(f"Pending speech transcription failed: {e}")
        finally:
            with self._context_lock:
                self._context_pending -= 1

    def _wait_for_context(self, timeout: float = 5.0) -> None:
        """Wait briefly for context transcription tasks to finish."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._context_lock:
                if self._context_pending <= 0:
                    return
            time.sleep(0.05)
        logger.warning("Timed out waiting for pending context transcription")

    @staticmethod
    def _compose_question_display(system_text: str, mic_text: str) -> str:
        """Human-readable view of what was merged (display only)."""
        parts = []
        if system_text.strip():
            parts.append(f"【面试官（系统音频）】\n{system_text.strip()}")
        if mic_text.strip():
            parts.append(f"【我（麦克风语音）】\n{mic_text.strip()}")
        return "\n\n".join(parts)

    # ── Tray / Window ──────────────────────────────────────────

    def _show_from_tray(self) -> None:
        self.showNormal()
        self.activateWindow()
        self.raise_()
        self._apply_stealth_mode()

    def _close_async_clients_and_loop(self) -> None:
        """Cleanly close async httpx clients and stop the background loop."""
        loop = self._async_loop
        if loop is None or loop.is_closed():
            return
        try:
            fut = asyncio.run_coroutine_threadsafe(
                self.llm_router.close_all(), loop
            )
            fut.result(timeout=2.0)
        except Exception:
            pass
        try:
            loop.call_soon_threadsafe(loop.stop)
        except Exception:
            pass
        self._async_loop = None

    def _quit_app(self) -> None:
        self._stop_listening()
        self.hotkey_handler.unregister()
        self.tray_icon.stop()
        self._close_async_clients_and_loop()
        QApplication.quit()

    # ── Settings (Full Hot-Reload) ──────────────────────────────

    def _open_settings(self) -> None:
        from ui.settings_dialog import SettingsDialog
        dialog = SettingsDialog(self.settings, self.lang, self)
        if dialog.exec():
            old_settings = self.settings
            self.settings = dialog.get_settings()
            save_settings(self.settings)
            self._apply_settings_hot_reload(old_settings, self.settings)

    def _apply_settings_hot_reload(self, old: dict, new: dict) -> None:
        """Apply updated settings immediately without requiring a restart."""
        # 1. Audio & VAD
        audio_old = old["audio"]
        audio_new = new["audio"]
        if audio_old.get("vad_engine", "silero") != audio_new.get("vad_engine", "silero"):
            self.vad = create_vad(
                engine=audio_new.get("vad_engine", "silero"),
                sample_rate=audio_new["sample_rate"],
                sensitivity=audio_new["vad_sensitivity"],
                silence_timeout=audio_new["silence_timeout"],
                min_speech_duration=audio_new["min_speech_duration"],
            )
            self.vad.set_segment_callback(self._on_speech_segment)
        else:
            self.vad.configure(
                sensitivity=audio_new["vad_sensitivity"],
                silence_timeout=audio_new["silence_timeout"],
                min_speech_duration=audio_new["min_speech_duration"],
            )

        previous_endpoint = self.audio_capture.output_endpoint_id
        endpoint = audio_new.get("output_device_id") or None
        name = audio_new.get("output_device_name") or ""
        self.audio_capture.output_endpoint_id = endpoint
        self.answer_panel.set_output_device(endpoint, name)
        if endpoint != previous_endpoint and self._audio_state == AUDIO_SYSTEM:
            self._restart_system_capture()

        # 2. STT
        stt_old = old["stt"]
        stt_new = new["stt"]
        self.stt_router.set_preferred_engine(stt_new.get("engine", "local"))
        self._configure_hf_mirror()

        # Update cloud engine immediately
        cloud = OpenAIWhisperEngine(
            api_key=stt_new["cloud"].get("api_key", ""),
            language=stt_new["cloud"].get("language", "auto"),
            base_url=_normalize_url(stt_new["cloud"].get("base_url", "")),
            sample_rate=audio_new["sample_rate"],
        )
        self.stt_router.set_cloud(cloud)

        # Reload local STT engine only if backend or model params actually changed
        old_l = stt_old["local"]
        new_l = stt_new["local"]
        local_changed = (
            old_l.get("backend", "whisper") != new_l.get("backend", "whisper")
            or old_l.get("model_size") != new_l.get("model_size")
            or old_l.get("device") != new_l.get("device")
            or old_l.get("compute_type") != new_l.get("compute_type")
            or old_l.get("hf_mirror") != new_l.get("hf_mirror")
            or (
                new_l.get("backend", "whisper") == "sensevoice"
                and old_l.get("language") != new_l.get("language")
            )
        )
        if local_changed:
            old_local = self.stt_router._local_engine
            if hasattr(old_local, "unload"):
                try:
                    old_local.unload()
                except Exception:
                    pass
            new_local = self._build_local_stt_engine(stt_new)
            self.stt_router.set_local(new_local)
            self._start_background_stt_preload()

        self.answer_panel.set_stt_backend(new_l.get("backend", "whisper"))

        # Re-sync hotwords, default language, correction rules & LLM glossary
        self._sync_stt_hotwords()

        # 3. LLM (close old async clients in background, rebuild router)
        old_router = self.llm_router
        if self._async_loop and not self._async_loop.is_closed():
            asyncio.run_coroutine_threadsafe(
                old_router.close_all(), self._async_loop
            )
        self._init_llm()

        # 4. UI / Stealth / Opacity / Always-on-top / Auto-mode / Hotkeys
        self.lang = new["ui"]["language"]
        self._auto_mode = bool(new["ui"].get("auto_mode", True))
        self.answer_panel.set_auto_mode(self._auto_mode)
        self.answer_panel.set_mic_hotkey_hint(
            new["ui"].get("mic_hotkey", "ctrl+shift+m")
        )

        stealth_enabled = bool(new["ui"].get("stealth_mode", True))
        self.answer_panel.set_stealth_state(stealth_enabled)

        opacity = max(50, min(100, int(new["ui"].get("window_opacity", 100))))
        self.setWindowOpacity(opacity / 100.0)

        was_on_top = bool(self.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        want_on_top = bool(new["ui"].get("always_on_top", True))
        if was_on_top != want_on_top:
            was_visible = self.isVisible()
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, want_on_top)
            if was_visible:
                self.show()

        # Re-apply stealth AFTER any setWindowFlag (which recreates HWND)
        self._apply_stealth_mode()
        self._register_all_hotkeys()
        self._update_status_bar()

        self._emit_transcript("设置已保存并立即生效", "系统")

    # ── Style ──────────────────────────────────────────────────

    def _apply_style(self) -> None:
        style_path = os.path.join(
            os.path.dirname(__file__), "resources", "style.qss"
        )
        if os.path.exists(style_path):
            with open(style_path, "r", encoding="utf-8") as f:
                self.setStyleSheet(f.read())

    # ── Events ─────────────────────────────────────────────────

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        # Apply Windows screen-capture exclusion once native HWND exists
        self._apply_stealth_mode()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.settings["ui"]["minimize_to_tray"]:
            self.hide()
            self.tray_icon.show()
            event.ignore()
        else:
            self._quit_app()
            event.accept()
