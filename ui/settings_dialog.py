"""Settings dialog."""

from copy import deepcopy
import logging
import threading
from typing import Any

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QTabWidget,
    QWidget, QFormLayout, QComboBox, QLineEdit,
    QSpinBox, QDoubleSpinBox, QCheckBox, QPushButton,
    QGroupBox, QDialogButtonBox, QLabel,
)

from core.audio.capture import AudioCapture
from core.llm.connection_test import (
    test_cloud_stt_connection,
    test_llm_connection,
)
from core.stt.whisper_local import WhisperLocalEngine
from ui.device_combo import OutputDeviceComboBox
from utils.i18n import tr

logger = logging.getLogger(__name__)

# Valid Anthropic Claude models shown as editable presets
CLAUDE_PRESET_MODELS = [
    "claude-sonnet-4-5-20250929",
    "claude-sonnet-4-6",
    "claude-opus-4-6",
    "claude-haiku-4-5-20251001",
]


def _normalize_url(url: str) -> str:
    """Normalize URL: strip, fix common unicode hyphen issues."""
    url = url.strip()
    url = url.replace("‑", "-")  # non-breaking hyphen
    url = url.replace("‒", "-")  # figure dash
    url = url.replace("–", "-")  # en dash
    url = url.replace("－", "-")  # fullwidth hyphen-minus
    return url


class SettingsDialog(QDialog):
    """Application settings dialog."""

    _llm_test_finished = pyqtSignal(bool, str)
    _stt_test_finished = pyqtSignal(bool, str)

    def __init__(
        self, settings: dict[str, Any], language: str,
        parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.settings = deepcopy(settings)
        self.lang = language
        self._mic_names: dict[int, str] = {}
        self._current_llm_provider: str = self.settings["llm"]["provider"]
        self._llm_test_finished.connect(self._on_llm_test_finished)
        self._stt_test_finished.connect(self._on_stt_test_finished)
        self._setup_ui()

    def _setup_ui(self) -> None:
        """Build the settings UI."""
        self.setWindowTitle(tr("settings_title", self.lang))
        self.setMinimumSize(540, 500)

        layout = QVBoxLayout(self)

        tabs = QTabWidget()
        tabs.addTab(self._create_audio_tab(), "音频")
        tabs.addTab(self._create_stt_tab(), "语音识别")
        tabs.addTab(self._create_llm_tab(), "大模型")
        tabs.addTab(self._create_ui_tab(), "界面")

        layout.addWidget(tabs)

        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save |
            QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self._save_and_accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def _create_audio_tab(self) -> QWidget:
        """Create audio settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        group = QGroupBox("音频捕获")
        form = QFormLayout(group)

        # Which playback device to capture (WASAPI loopback)
        self.output_device = OutputDeviceComboBox()
        self.output_device.set_selection(
            self.settings["audio"].get("output_device_id") or None,
            self.settings["audio"].get("output_device_name") or "",
        )
        self.output_device.setMinimumWidth(320)
        form.addRow("采集的播放设备", self.output_device)

        self.vad_sens = QSpinBox()
        self.vad_sens.setRange(0, 3)
        self.vad_sens.setValue(self.settings["audio"]["vad_sensitivity"])
        self.vad_sens.setToolTip("0=最灵敏, 3=最不灵敏")
        form.addRow("VAD 灵敏度", self.vad_sens)

        self.silence_to = QDoubleSpinBox()
        self.silence_to.setRange(0.5, 5.0)
        self.silence_to.setSingleStep(0.1)
        self.silence_to.setValue(self.settings["audio"]["silence_timeout"])
        form.addRow("静音超时(秒)", self.silence_to)

        self.min_duration = QDoubleSpinBox()
        self.min_duration.setRange(0.2, 3.0)
        self.min_duration.setSingleStep(0.1)
        self.min_duration.setValue(self.settings["audio"]["min_speech_duration"])
        form.addRow("最短语音(秒)", self.min_duration)

        # ── Microphone (the "my own voice" capture mode) ──
        self.mic_device = QComboBox()
        self.mic_device.addItem("自动（推荐）", None)
        try:
            for dev in AudioCapture.list_input_devices():
                self._mic_names[dev["id"]] = dev["name"]
                self.mic_device.addItem(
                    f"[{dev['id']}] {dev['name']} ({dev['hostapi']})",
                    dev["id"],
                )
        except Exception as e:
            logger.warning(f"Failed to enumerate input devices: {e}")

        current_mic = self.settings["audio"].get("mic_device_id")
        mic_index = self.mic_device.findData(current_mic)
        self.mic_device.setCurrentIndex(mic_index if mic_index >= 0 else 0)
        self.mic_device.setToolTip(
            "「我要发言」模式使用的麦克风。已排除 Stereo Mix 等系统音频设备，"
            "因为 Windows 的默认输入设备常常正是 Stereo Mix 而不是麦克风。"
        )
        form.addRow("麦克风设备", self.mic_device)

        self.mic_max_duration = QSpinBox()
        self.mic_max_duration.setRange(30, 600)
        self.mic_max_duration.setSingleStep(10)
        self.mic_max_duration.setSuffix(" 秒")
        self.mic_max_duration.setValue(
            int(self.settings["audio"].get("mic_max_duration", 180) or 180)
        )
        self.mic_max_duration.setToolTip("单次麦克风发言的时长上限，到点自动结束并发送")
        form.addRow("麦克风最长发言", self.mic_max_duration)

        self.mic_auto_resume = QCheckBox("结束发言并发送后，自动恢复监听系统音频")
        self.mic_auto_resume.setChecked(
            bool(self.settings["audio"].get("mic_auto_resume", False))
        )
        form.addRow("发言后自动恢复", self.mic_auto_resume)

        layout.addWidget(group)
        layout.addStretch()
        return widget

    def _create_stt_tab(self) -> QWidget:
        """Create STT settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        group = QGroupBox("语音识别引擎")
        form = QFormLayout(group)

        self.stt_engine = QComboBox()
        self.stt_engine.addItems(["local", "cloud"])
        self.stt_engine.setCurrentText(self.settings["stt"]["engine"])
        self.stt_engine.currentTextChanged.connect(self._on_stt_engine_changed)
        form.addRow("优先引擎", self.stt_engine)

        model_row = QHBoxLayout()
        self.whisper_model = QComboBox()
        self.whisper_model.addItems(["tiny", "base", "small", "medium", "large-v3"])
        self.whisper_model.setCurrentText(self.settings["stt"]["local"]["model_size"])
        self.whisper_model.currentTextChanged.connect(self._update_model_cache_status)
        model_row.addWidget(self.whisper_model, stretch=1)

        self.model_cache_label = QLabel()
        self.model_cache_label.setStyleSheet("font-size: 12px;")
        model_row.addWidget(self.model_cache_label)
        form.addRow("Whisper 模型", model_row)

        self.stt_device = QComboBox()
        self.stt_device.addItems(["auto", "cpu", "cuda"])
        self.stt_device.setCurrentText(self.settings["stt"]["local"]["device"])
        form.addRow("推理设备", self.stt_device)

        self.hf_mirror = QLineEdit()
        self.hf_mirror.setText(self.settings["stt"]["local"].get("hf_mirror", ""))
        self.hf_mirror.setPlaceholderText("如 https://hf-mirror.com（国内用户建议填写）")
        form.addRow("HF 镜像", self.hf_mirror)

        self.custom_hotwords = QLineEdit()
        self.custom_hotwords.setText(
            self.settings["stt"]["local"].get("custom_hotwords", "")
        )
        self.custom_hotwords.setPlaceholderText(
            "额外专有名词（逗号分隔），如：Kubernetes, マイクロサービス, 公司名"
        )
        self.custom_hotwords.setToolTip(
            "会自动与个人情报/岗位 JD 提取的关键词合并，注入 Whisper 提高专有名词识别率"
        )
        form.addRow("自定义识别热词", self.custom_hotwords)

        self.cloud_provider = QComboBox()
        self.cloud_provider.addItems(["openai"])
        current_cloud_provider = self.settings["stt"]["cloud"].get("provider", "openai")
        if self.cloud_provider.findText(current_cloud_provider) < 0:
            current_cloud_provider = "openai"
        self.cloud_provider.setCurrentText(current_cloud_provider)
        form.addRow("云端提供商", self.cloud_provider)

        self.cloud_api_key = QLineEdit()
        self.cloud_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.cloud_api_key.setText(self.settings["stt"]["cloud"]["api_key"])
        self.cloud_api_key.setPlaceholderText("输入云端 STT API Key（作为主引擎或兜底）")
        form.addRow("云端 API Key", self.cloud_api_key)

        self.cloud_base_url = QLineEdit()
        self.cloud_base_url.setText(self.settings["stt"]["cloud"].get("base_url", ""))
        self.cloud_base_url.setPlaceholderText("留空使用官方地址，或填 OpenAI 兼容端点")
        form.addRow("云端 STT Endpoint", self.cloud_base_url)

        stt_test_row = QHBoxLayout()
        self.test_stt_btn = QPushButton("🔌 测试云端 STT 连接")
        self.test_stt_btn.setObjectName("compactButton")
        self.test_stt_btn.setToolTip("检查云端 STT API Key 与端点连通性（使用免费 /models 接口，不计音频费用）")
        self.test_stt_btn.clicked.connect(self._on_test_stt_clicked)
        stt_test_row.addWidget(self.test_stt_btn)

        self.stt_test_status = QLabel("")
        self.stt_test_status.setWordWrap(True)
        self.stt_test_status.setStyleSheet("font-size: 12px; color: #a6adc8;")
        stt_test_row.addWidget(self.stt_test_status, stretch=1)
        form.addRow("连接测试", stt_test_row)

        layout.addWidget(group)
        layout.addStretch()

        self._update_model_cache_status(self.whisper_model.currentText())
        self._on_stt_engine_changed(self.settings["stt"]["engine"])
        return widget

    def _update_model_cache_status(self, model_size: str) -> None:
        if WhisperLocalEngine.is_model_cached(model_size):
            self.model_cache_label.setText("✓ 本地已缓存")
            self.model_cache_label.setStyleSheet("color: #a6e3a1; font-size: 12px;")
        else:
            self.model_cache_label.setText("⚠ 未缓存（将自动下载）")
            self.model_cache_label.setStyleSheet("color: #f9e2af; font-size: 12px;")

    def _on_test_stt_clicked(self) -> None:
        api_key = self.cloud_api_key.text().strip()
        base_url = _normalize_url(self.cloud_base_url.text())
        self.test_stt_btn.setEnabled(False)
        self.stt_test_status.setText("正在测试连接...")
        self.stt_test_status.setStyleSheet("color: #89b4fa; font-size: 12px;")

        def _worker() -> None:
            ok, msg = test_cloud_stt_connection(api_key, base_url)
            try:
                self._stt_test_finished.emit(ok, msg)
            except RuntimeError:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _on_stt_test_finished(self, ok: bool, msg: str) -> None:
        self.test_stt_btn.setEnabled(True)
        color = "#a6e3a1" if ok else "#f38ba8"
        self.stt_test_status.setText(msg)
        self.stt_test_status.setStyleSheet(f"color: {color}; font-size: 12px;")

    def _on_stt_engine_changed(self, engine: str) -> None:
        """Keep fallback controls accessible while highlighting primary engine."""
        # Local controls are always editable as fallback/primary; highlight
        # via enabled state only when appropriate. Cloud key stays editable
        # even in local mode so users can configure cloud fallback!
        self.whisper_model.setEnabled(True)
        self.stt_device.setEnabled(True)
        self.hf_mirror.setEnabled(True)
        self.cloud_provider.setEnabled(True)
        self.cloud_api_key.setEnabled(True)
        self.cloud_base_url.setEnabled(True)

    def _create_llm_tab(self) -> QWidget:
        """Create LLM settings tab with support for multiple providers."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        group = QGroupBox("大模型配置")
        self._llm_form = QFormLayout(group)

        # Provider selector
        self.llm_provider = QComboBox()
        self.llm_provider.addItems(["claude", "openai", "gemini", "deepseek", "custom"])
        self.llm_provider.setCurrentText(self.settings["llm"]["provider"])
        self.llm_provider.currentTextChanged.connect(self._on_llm_provider_changed)
        self._llm_form.addRow("提供商", self.llm_provider)

        # ── Claude-specific ──
        self.claude_api_key = QLineEdit()
        self.claude_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.claude_api_key.setText(self.settings["llm"]["claude"]["api_key"])
        self.claude_api_key.setPlaceholderText("sk-ant-...")
        self._llm_form.addRow("Claude API Key", self.claude_api_key)

        self.claude_model = QComboBox()
        self.claude_model.setEditable(True)
        self.claude_model.addItems(CLAUDE_PRESET_MODELS)
        saved_claude_model = self.settings["llm"]["claude"].get("model", "")
        if saved_claude_model:
            self.claude_model.setCurrentText(saved_claude_model)
        self._llm_form.addRow("Claude 模型", self.claude_model)

        self.claude_base_url = QLineEdit()
        self.claude_base_url.setText(
            self.settings["llm"]["claude"].get("base_url", "https://api.anthropic.com")
        )
        self.claude_base_url.setPlaceholderText("https://api.anthropic.com")
        self._llm_form.addRow("Claude Endpoint", self.claude_base_url)

        # ── OpenAI-compatible (shared for openai/gemini/deepseek/custom) ──
        self.oai_api_key = QLineEdit()
        self.oai_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.oai_api_key.setPlaceholderText("sk-...")
        self._llm_form.addRow("API Key", self.oai_api_key)

        self.oai_model = QLineEdit()
        self.oai_model.setPlaceholderText("模型名称")
        self._llm_form.addRow("模型", self.oai_model)

        self.oai_base_url = QLineEdit()
        self.oai_base_url.setPlaceholderText("https://api.example.com/v1")
        self._llm_form.addRow("Endpoint URL", self.oai_base_url)

        # ── Common settings ──
        self.max_tokens = QSpinBox()
        self.max_tokens.setRange(128, 4096)
        self.max_tokens.setSingleStep(128)
        self.max_tokens.setValue(self.settings["llm"]["max_tokens"])
        self._llm_form.addRow("最大 Token 数", self.max_tokens)

        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0.0, 2.0)
        self.temperature.setSingleStep(0.1)
        self.temperature.setValue(self.settings["llm"]["temperature"])
        self._llm_form.addRow("Temperature", self.temperature)

        self.history_turns = QSpinBox()
        self.history_turns.setRange(0, 15)
        self.history_turns.setValue(
            int(self.settings["llm"].get("history_turns", 5))
        )
        self.history_turns.setSuffix(" 轮")
        self.history_turns.setToolTip("保留最近几轮问答上下文用于面试官追问（0=不保留历史）")
        self._llm_form.addRow("多轮对话记忆", self.history_turns)

        self.llm_streaming = QCheckBox("开启流式输出（边生成边显示，显著降低等待感）")
        self.llm_streaming.setChecked(
            bool(self.settings["llm"].get("streaming", True))
        )
        self._llm_form.addRow("流式输出", self.llm_streaming)

        llm_test_row = QHBoxLayout()
        self.test_llm_btn = QPushButton("🔌 测试 LLM 连接")
        self.test_llm_btn.setObjectName("compactButton")
        self.test_llm_btn.setToolTip(
            "测试当前选中提供商的 API Key 与端点连通性（优先调用免费 /models 接口）"
        )
        self.test_llm_btn.clicked.connect(self._on_test_llm_clicked)
        llm_test_row.addWidget(self.test_llm_btn)

        self.llm_test_status = QLabel("")
        self.llm_test_status.setWordWrap(True)
        self.llm_test_status.setStyleSheet("font-size: 12px; color: #a6adc8;")
        llm_test_row.addWidget(self.llm_test_status, stretch=1)
        self._llm_form.addRow("连接测试", llm_test_row)

        layout.addWidget(group)
        layout.addStretch()

        # Populate initial fields without clobbering anything
        self._load_llm_provider_fields(self._current_llm_provider)
        return widget

    def _on_test_llm_clicked(self) -> None:
        provider = self.llm_provider.currentText()
        if provider == "claude":
            api_key = self.claude_api_key.text().strip()
            model = self.claude_model.currentText().strip()
            base_url = _normalize_url(self.claude_base_url.text())
        else:
            api_key = self.oai_api_key.text().strip()
            model = self.oai_model.text().strip()
            base_url = _normalize_url(self.oai_base_url.text())

        self.test_llm_btn.setEnabled(False)
        self.llm_test_status.setText("正在测试连接...")
        self.llm_test_status.setStyleSheet("color: #89b4fa; font-size: 12px;")

        def _worker() -> None:
            ok, msg = test_llm_connection(provider, api_key, model, base_url)
            try:
                self._llm_test_finished.emit(ok, msg)
            except RuntimeError:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _on_llm_test_finished(self, ok: bool, msg: str) -> None:
        self.test_llm_btn.setEnabled(True)
        color = "#a6e3a1" if ok else "#f38ba8"
        self.llm_test_status.setText(msg)
        self.llm_test_status.setStyleSheet(f"color: {color}; font-size: 12px;")

    def _flush_current_llm_provider_fields(self) -> None:
        """Persist in-progress edits for the currently shown LLM provider."""
        prev = self._current_llm_provider
        if prev == "claude":
            self.settings["llm"]["claude"]["api_key"] = self.claude_api_key.text()
            self.settings["llm"]["claude"]["model"] = self.claude_model.currentText().strip()
            self.settings["llm"]["claude"]["base_url"] = _normalize_url(
                self.claude_base_url.text()
            )
        elif prev in self.settings["llm"] and isinstance(self.settings["llm"][prev], dict):
            self.settings["llm"][prev]["api_key"] = self.oai_api_key.text()
            self.settings["llm"][prev]["model"] = self.oai_model.text().strip()
            self.settings["llm"][prev]["base_url"] = _normalize_url(
                self.oai_base_url.text()
            )

    def _load_llm_provider_fields(self, provider: str) -> None:
        """Show and populate fields for ``provider``."""
        is_claude = (provider == "claude")

        for w in (self.claude_api_key, self.claude_model, self.claude_base_url):
            self._llm_form.setRowVisible(w, is_claude)
        for w in (self.oai_api_key, self.oai_model, self.oai_base_url):
            self._llm_form.setRowVisible(w, not is_claude)

        if is_claude:
            cfg = self.settings["llm"].get("claude", {})
            self.claude_api_key.setText(cfg.get("api_key", ""))
            self.claude_model.setCurrentText(cfg.get("model", ""))
            self.claude_base_url.setText(cfg.get("base_url", ""))
        else:
            cfg = self.settings["llm"].get(provider, {})
            self.oai_api_key.setText(cfg.get("api_key", ""))
            self.oai_model.setText(cfg.get("model", ""))
            self.oai_base_url.setText(cfg.get("base_url", ""))
            self.oai_base_url.setReadOnly(False)
            self.oai_model.setReadOnly(False)

    def _on_llm_provider_changed(self, provider: str) -> None:
        """Save previous provider's edits before switching to ``provider``."""
        self._flush_current_llm_provider_fields()
        self._current_llm_provider = provider
        self._load_llm_provider_fields(provider)

    def _create_ui_tab(self) -> QWidget:
        """Create UI settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        group = QGroupBox("界面与隐私设置")
        form = QFormLayout(group)

        self.ui_language = QComboBox()
        self.ui_language.addItems(["zh", "en"])
        self.ui_language.setCurrentText(self.settings["ui"]["language"])
        form.addRow("界面语言", self.ui_language)

        self.always_on_top = QCheckBox("窗口始终置顶")
        self.always_on_top.setChecked(self.settings["ui"]["always_on_top"])
        form.addRow("窗口置顶", self.always_on_top)

        self.stealth_mode = QCheckBox("对共享屏幕与截屏隐身（仅自己屏幕可见）")
        self.stealth_mode.setChecked(
            bool(self.settings["ui"].get("stealth_mode", True))
        )
        form.addRow("防共享屏幕隐身", self.stealth_mode)

        self.window_opacity = QSpinBox()
        self.window_opacity.setRange(50, 100)
        self.window_opacity.setSingleStep(5)
        self.window_opacity.setSuffix(" %")
        self.window_opacity.setValue(
            int(self.settings["ui"].get("window_opacity", 100))
        )
        form.addRow("窗口不透明度", self.window_opacity)

        self.hotkey_input = QLineEdit()
        self.hotkey_input.setText(self.settings["ui"]["hotkey"])
        self.hotkey_input.setPlaceholderText("如: ctrl+shift+a")
        form.addRow("手动捕获快捷键", self.hotkey_input)

        self.boss_hotkey_input = QLineEdit()
        self.boss_hotkey_input.setText(
            self.settings["ui"].get("boss_hotkey", "ctrl+shift+h")
        )
        self.boss_hotkey_input.setPlaceholderText("如: ctrl+shift+h（一键隐藏/显示窗口）")
        form.addRow("老板键（隐/显）", self.boss_hotkey_input)

        self.mic_hotkey_input = QLineEdit()
        self.mic_hotkey_input.setText(
            self.settings["ui"].get("mic_hotkey", "ctrl+shift+m")
        )
        self.mic_hotkey_input.setPlaceholderText("如: ctrl+shift+m（开始/结束麦克风发言）")
        form.addRow("发言快捷键", self.mic_hotkey_input)

        self.auto_mode = QCheckBox("检测到提问结束自动生成回答（取消则仅手动触发）")
        self.auto_mode.setChecked(self.settings["ui"]["auto_mode"])
        form.addRow("自动模式", self.auto_mode)

        self.min_to_tray = QCheckBox("点击关闭按钮时最小化到系统托盘")
        self.min_to_tray.setChecked(self.settings["ui"]["minimize_to_tray"])
        form.addRow("最小化到托盘", self.min_to_tray)

        layout.addWidget(group)
        layout.addStretch()
        return widget

    def _save_and_accept(self) -> None:
        """Apply settings and close."""
        # Audio
        self.settings["audio"]["output_device_id"] = (
            self.output_device.current_endpoint_id() or None
        )
        self.settings["audio"]["output_device_name"] = (
            self.output_device.current_endpoint_name()
        )
        self.settings["audio"]["vad_sensitivity"] = self.vad_sens.value()
        self.settings["audio"]["silence_timeout"] = self.silence_to.value()
        self.settings["audio"]["min_speech_duration"] = self.min_duration.value()

        mic_id = self.mic_device.currentData()
        self.settings["audio"]["mic_device_id"] = mic_id
        self.settings["audio"]["mic_device_name"] = (
            self._mic_names.get(mic_id, "") if mic_id is not None else ""
        )
        self.settings["audio"]["mic_max_duration"] = float(
            self.mic_max_duration.value()
        )
        self.settings["audio"]["mic_auto_resume"] = self.mic_auto_resume.isChecked()

        # STT
        self.settings["stt"]["engine"] = self.stt_engine.currentText()
        self.settings["stt"]["local"]["model_size"] = self.whisper_model.currentText()
        self.settings["stt"]["local"]["device"] = self.stt_device.currentText()
        self.settings["stt"]["local"]["hf_mirror"] = _normalize_url(self.hf_mirror.text())
        self.settings["stt"]["local"]["custom_hotwords"] = self.custom_hotwords.text().strip()
        self.settings["stt"]["cloud"]["provider"] = self.cloud_provider.currentText()
        self.settings["stt"]["cloud"]["api_key"] = self.cloud_api_key.text()
        self.settings["stt"]["cloud"]["base_url"] = _normalize_url(
            self.cloud_base_url.text()
        )

        # LLM — flush whichever provider is currently displayed
        self._flush_current_llm_provider_fields()
        self.settings["llm"]["provider"] = self.llm_provider.currentText()
        self.settings["llm"]["max_tokens"] = self.max_tokens.value()
        self.settings["llm"]["temperature"] = self.temperature.value()
        self.settings["llm"]["history_turns"] = self.history_turns.value()
        self.settings["llm"]["streaming"] = self.llm_streaming.isChecked()

        # UI
        self.settings["ui"]["language"] = self.ui_language.currentText()
        self.settings["ui"]["always_on_top"] = self.always_on_top.isChecked()
        self.settings["ui"]["stealth_mode"] = self.stealth_mode.isChecked()
        self.settings["ui"]["window_opacity"] = self.window_opacity.value()
        self.settings["ui"]["hotkey"] = self.hotkey_input.text().strip()
        self.settings["ui"]["boss_hotkey"] = self.boss_hotkey_input.text().strip()
        self.settings["ui"]["mic_hotkey"] = self.mic_hotkey_input.text().strip()
        self.settings["ui"]["auto_mode"] = self.auto_mode.isChecked()
        self.settings["ui"]["minimize_to_tray"] = self.min_to_tray.isChecked()

        self.accept()

    def get_settings(self) -> dict[str, Any]:
        """Return the modified settings."""
        return self.settings
