"""Answer display panel with streaming output, editable question, Q&A history,
answer lock, quick language lock, and stealth toggle.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from PyQt6.QtCore import QEvent, QObject, Qt, pyqtSignal
from PyQt6.QtGui import QTextCursor
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ui.device_combo import OutputDeviceComboBox
from utils.i18n import tr

ANSWER_LANGUAGE_OPTIONS: list[tuple[str, str]] = [
    ("auto", "语言: 自动"),
    ("zh", "中文"),
    ("ja", "日本語"),
    ("en", "English"),
    ("ko", "한국어"),
    ("de", "Deutsch"),
    ("fr", "Français"),
    ("es", "Español"),
]


@dataclass
class QAEntry:
    """One question/answer pair stored in the session history."""

    timestamp: str
    question: str
    answer: str


class _CtrlEnterFilter(QObject):
    """Emits a callback when Ctrl+Enter is pressed in the question editor."""

    def __init__(self, callback, parent=None) -> None:
        super().__init__(parent)
        self._callback = callback

    def eventFilter(self, obj, event) -> bool:
        if (
            event.type() == QEvent.Type.KeyPress
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        ):
            self._callback()
            return True
        return super().eventFilter(obj, event)


class AnswerPanel(QWidget):
    """Right-side panel showing status, transcript, question, and AI answer."""

    answer_ready = pyqtSignal(str)
    toggle_listening = pyqtSignal()            # start/stop listening button
    toggle_mic = pyqtSignal()                  # mic speak/finish button
    output_device_changed = pyqtSignal(object, str)  # endpoint id (None=auto), name
    stealth_toggled = pyqtSignal(bool)         # screen-share stealth on/off
    auto_mode_toggled = pyqtSignal(bool)       # auto vs manual LLM trigger
    answer_language_changed = pyqtSignal(str)  # 'auto', 'zh', 'ja', 'en', ...
    stt_backend_changed = pyqtSignal(str)      # 'whisper' or 'sensevoice'
    regenerate_requested = pyqtSignal(str)     # user edited/submitted question
    new_session_requested = pyqtSignal()       # clear history + merge context

    def __init__(self, language: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.lang = language
        self._max_transcript_lines = 500
        self._qa_history: list[QAEntry] = []
        self._history_index: int = -1
        self._answer_locked: bool = False
        self._unread_while_locked: int = 0
        self._streaming_active: bool = False
        self._streaming_buffer: str = ""
        self._streaming_question: str = ""
        self._answer_font_size: int = 13
        self._setup_ui()

    def _setup_ui(self) -> None:
        """Build the answer panel UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # ── Toolbar row (start + mic + status + language + stealth + mode) ──
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)

        self.start_btn = QPushButton(tr("start", self.lang))
        self.start_btn.setCheckable(True)
        self.start_btn.clicked.connect(self._on_toggle)
        toolbar.addWidget(self.start_btn)

        # Microphone button: switches capture from system audio to the
        # user's own microphone for the duration of one utterance.
        self.mic_btn = QPushButton(tr("mic_start", self.lang))
        self.mic_btn.setObjectName("micButton")
        self.mic_btn.setCheckable(True)
        self.mic_btn.setEnabled(False)  # only usable while system audio runs
        self.mic_btn.setToolTip(
            "停止采集面试官音频，改为录制并识别你自己的麦克风语音；"
            "再次点击会结束发言，并把内容与之前识别的系统音频一起发给大模型"
        )
        self.mic_btn.clicked.connect(self._on_mic_toggle)
        toolbar.addWidget(self.mic_btn)

        self.status_label = QLabel(tr("paused", self.lang))
        self.status_label.setStyleSheet("color: #888; font-size: 12px;")
        toolbar.addWidget(self.status_label)

        toolbar.addStretch()

        # Quick answer language lock (prevents STT mixed-language flips)
        self.answer_lang_combo = QComboBox()
        for code, label in ANSWER_LANGUAGE_OPTIONS:
            self.answer_lang_combo.addItem(label, code)
        self.answer_lang_combo.setToolTip(
            "锁定 AI 回答语言。「自动」跟随识别到的面试官语言；"
            "中英/日英夹杂时建议手动锁定目标面试语言"
        )
        self.answer_lang_combo.setMaximumWidth(102)
        self.answer_lang_combo.currentIndexChanged.connect(
            self._on_answer_lang_changed
        )
        toolbar.addWidget(self.answer_lang_combo)

        # One-click screen-share stealth toggle
        self.stealth_btn = QPushButton(tr("stealth_on", self.lang))
        self.stealth_btn.setObjectName("stealthButton")
        self.stealth_btn.setCheckable(True)
        self.stealth_btn.setChecked(True)
        self.stealth_btn.setToolTip(
            "开启后，Zoom/Teams/腾讯会议的共享屏幕和截屏均看不到本窗口（仅自己屏幕可见）"
        )
        self.stealth_btn.clicked.connect(self._on_stealth_clicked)
        toolbar.addWidget(self.stealth_btn)

        self.auto_mode_btn = QPushButton(f"⚡ {tr('auto_mode', self.lang)}")
        self.auto_mode_btn.setObjectName("autoModeButton")
        self.auto_mode_btn.setCheckable(True)
        self.auto_mode_btn.setChecked(True)
        self.auto_mode_btn.setToolTip(
            "点击一键切换：\n"
            "• 自动模式：检测到面试官说完自动调用大模型\n"
            "• 手动模式：仅实时转写到问题框，按 Ctrl+Enter 或捕获快捷键才调用大模型"
        )
        self.auto_mode_btn.clicked.connect(self._on_auto_mode_clicked)
        toolbar.addWidget(self.auto_mode_btn)
        # Backwards-compatible alias
        self.auto_label = self.auto_mode_btn

        layout.addLayout(toolbar)

        # ── Capture device + quick STT backend + audio level in one compact row ──
        audio_row = QHBoxLayout()
        audio_row.setSpacing(6)

        self.device_combo = OutputDeviceComboBox()
        self.device_combo.device_changed.connect(self.output_device_changed.emit)
        audio_row.addWidget(self.device_combo)

        self.stt_backend_combo = QComboBox()
        self.stt_backend_combo.addItem("🎙 Whisper", "whisper")
        self.stt_backend_combo.addItem("⚡ SenseVoice", "sensevoice")
        self.stt_backend_combo.setMaximumWidth(122)
        self.stt_backend_combo.setToolTip(
            "一键切换本地识别引擎：\n"
            "• Whisper：GPU 加速 + 热词加权，支持多语种与长句\n"
            "• SenseVoice：阿里 FunASR 极速引擎（<80ms），中文+英文黑话混说极强"
        )
        self.stt_backend_combo.currentIndexChanged.connect(
            self._on_stt_backend_changed
        )
        audio_row.addWidget(self.stt_backend_combo)

        self.audio_level = QProgressBar()
        self.audio_level.setRange(0, 100)
        self.audio_level.setValue(0)
        self.audio_level.setTextVisible(False)
        self.audio_level.setFixedHeight(6)
        self.audio_level.setToolTip("音频电平")
        audio_row.addWidget(self.audio_level, stretch=1)
        layout.addLayout(audio_row)

        # ── Question box (editable for fixing STT typos or pasting prompts) ──
        question_group = QGroupBox(tr("question", self.lang))
        question_layout = QVBoxLayout(question_group)
        question_layout.setSpacing(4)

        self.question_text = QTextEdit()
        self.question_text.setReadOnly(False)
        self.question_text.setMinimumHeight(82)
        self.question_text.setPlaceholderText(
            "面试问题将在这里实时显示；你也可以直接修改错别字或粘贴题目，按 Ctrl+Enter 发送生成..."
        )
        self._ctrl_enter_filter = _CtrlEnterFilter(
            self._on_regenerate_clicked, self.question_text
        )
        self.question_text.installEventFilter(self._ctrl_enter_filter)
        question_layout.addWidget(self.question_text)

        q_actions = QHBoxLayout()
        q_actions.setSpacing(6)
        q_hint = QLabel("可编辑/粘贴，Ctrl+Enter 立即生成")
        q_hint.setStyleSheet("color: #6c7086; font-size: 11px;")
        q_actions.addWidget(q_hint)
        q_actions.addStretch()

        self.clear_question_btn = QPushButton("清空")
        self.clear_question_btn.setObjectName("compactButton")
        self.clear_question_btn.clicked.connect(self.question_text.clear)
        q_actions.addWidget(self.clear_question_btn)

        self.regenerate_btn = QPushButton("✨ 生成 / 重新生成")
        self.regenerate_btn.setObjectName("primaryActionButton")
        self.regenerate_btn.setToolTip("基于当前问题框文本重新生成回答 (Ctrl+Enter)")
        self.regenerate_btn.clicked.connect(self._on_regenerate_clicked)
        q_actions.addWidget(self.regenerate_btn)

        question_layout.addLayout(q_actions)
        layout.addWidget(question_group, stretch=1)

        # ── Bottom tab area: Transcript + Answer ──
        self.tabs = QTabWidget()

        # Tab 1: Transcript log (QPlainTextEdit with bounded block count = fast)
        self.transcript_text = QPlainTextEdit()
        self.transcript_text.setReadOnly(True)
        self.transcript_text.setMaximumBlockCount(self._max_transcript_lines)
        self.transcript_text.setPlaceholderText(
            "系统音频识别记录将在这里实时显示...\n"
            "用于确认音频捕获和语音识别是否正常工作。"
        )
        self.tabs.addTab(self.transcript_text, "📝 识别记录")

        # Tab 2: AI Answer (history nav + lock + new session + font size + copy)
        answer_widget = QWidget()
        answer_layout = QVBoxLayout(answer_widget)
        answer_layout.setContentsMargins(4, 4, 4, 4)
        answer_layout.setSpacing(4)

        answer_bar = QHBoxLayout()
        answer_bar.setSpacing(4)

        self.prev_answer_btn = QPushButton("◀")
        self.prev_answer_btn.setObjectName("compactButton")
        self.prev_answer_btn.setFixedWidth(28)
        self.prev_answer_btn.setToolTip("上一条回答")
        self.prev_answer_btn.clicked.connect(self._show_prev_answer)
        answer_bar.addWidget(self.prev_answer_btn)

        self.history_label = QLabel("0 / 0")
        self.history_label.setStyleSheet("color: #a6adc8; font-size: 12px;")
        answer_bar.addWidget(self.history_label)

        self.next_answer_btn = QPushButton("▶")
        self.next_answer_btn.setObjectName("compactButton")
        self.next_answer_btn.setFixedWidth(28)
        self.next_answer_btn.setToolTip("下一条回答")
        self.next_answer_btn.clicked.connect(self._show_next_answer)
        answer_bar.addWidget(self.next_answer_btn)

        self.lock_answer_btn = QPushButton("🔒 锁定")
        self.lock_answer_btn.setObjectName("lockButton")
        self.lock_answer_btn.setCheckable(True)
        self.lock_answer_btn.setToolTip(
            "锁定当前屏幕上的回答，防止正在朗读时被新识别出的问题冲掉"
            "（新回答仍会保存在历史记录里）"
        )
        self.lock_answer_btn.toggled.connect(self._on_lock_toggled)
        answer_bar.addWidget(self.lock_answer_btn)

        answer_bar.addStretch()

        self.new_session_btn = QPushButton("🧹 新面试")
        self.new_session_btn.setObjectName("compactButton")
        self.new_session_btn.setToolTip("清空多轮对话记忆、合并上下文与本场问答历史")
        self.new_session_btn.clicked.connect(self._on_new_session_clicked)
        answer_bar.addWidget(self.new_session_btn)

        self.font_dec_btn = QPushButton("A-")
        self.font_dec_btn.setObjectName("compactButton")
        self.font_dec_btn.setFixedWidth(30)
        self.font_dec_btn.setToolTip("缩小回答字号")
        self.font_dec_btn.clicked.connect(lambda: self._adjust_answer_font(-1))
        answer_bar.addWidget(self.font_dec_btn)

        self.font_inc_btn = QPushButton("A+")
        self.font_inc_btn.setObjectName("compactButton")
        self.font_inc_btn.setFixedWidth(30)
        self.font_inc_btn.setToolTip("放大回答字号")
        self.font_inc_btn.clicked.connect(lambda: self._adjust_answer_font(1))
        answer_bar.addWidget(self.font_inc_btn)

        self.copy_btn = QPushButton("复制回答")
        self.copy_btn.setObjectName("copyButton")
        self.copy_btn.clicked.connect(self._copy_answer)
        answer_bar.addWidget(self.copy_btn)

        answer_layout.addLayout(answer_bar)

        self.answer_text = QTextEdit()
        self.answer_text.setReadOnly(True)
        self.answer_text.setPlaceholderText("AI 生成的回答建议将在这里显示...")
        self._apply_answer_font()
        answer_layout.addWidget(self.answer_text)

        self.tabs.addTab(answer_widget, "💬 AI 回答")

        layout.addWidget(self.tabs, stretch=1)
        self._update_history_controls()

    # ── Public API ────────────────────────────────────────────

    def _on_toggle(self) -> None:
        self.toggle_listening.emit()

    def _on_mic_toggle(self) -> None:
        self.toggle_mic.emit()

    def _on_stealth_clicked(self, checked: bool) -> None:
        self.set_stealth_state(checked)
        self.stealth_toggled.emit(checked)

    def _on_auto_mode_clicked(self, checked: bool) -> None:
        self.set_auto_mode(checked)
        self.auto_mode_toggled.emit(checked)

    def _on_answer_lang_changed(self, index: int) -> None:
        if index < 0:
            return
        code = self.answer_lang_combo.itemData(index) or "auto"
        self.answer_language_changed.emit(code)

    def _on_stt_backend_changed(self, index: int) -> None:
        if index < 0:
            return
        backend = self.stt_backend_combo.itemData(index) or "whisper"
        self.stt_backend_changed.emit(backend)

    def set_stt_backend(self, backend: str) -> None:
        """Select local STT backend in quick switcher without re-emitting."""
        self.stt_backend_combo.blockSignals(True)
        idx = self.stt_backend_combo.findData((backend or "whisper").lower())
        self.stt_backend_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.stt_backend_combo.blockSignals(False)

    def _on_regenerate_clicked(self) -> None:
        text = self.question_text.toPlainText().strip()
        if text:
            self.regenerate_requested.emit(text)

    def _on_new_session_clicked(self) -> None:
        self.clear_qa_history()
        self.new_session_requested.emit()

    def _on_lock_toggled(self, locked: bool) -> None:
        self._answer_locked = locked
        self.lock_answer_btn.setText("🔓 已锁定" if locked else "🔒 锁定")
        if not locked and self._unread_while_locked > 0 and self._qa_history:
            self._unread_while_locked = 0
            self._history_index = len(self._qa_history) - 1
            self.answer_text.setPlainText(self._qa_history[self._history_index].answer)
        self._update_history_controls()

    def set_stealth_state(self, enabled: bool) -> None:
        """Sync stealth button visual state without re-emitting."""
        self.stealth_btn.blockSignals(True)
        self.stealth_btn.setChecked(enabled)
        self.stealth_btn.setText(
            tr("stealth_on", self.lang) if enabled else tr("stealth_off", self.lang)
        )
        self.stealth_btn.blockSignals(False)

    def set_auto_mode(self, enabled: bool) -> None:
        """Update auto/manual mode toggle button without re-emitting."""
        self.auto_mode_btn.blockSignals(True)
        self.auto_mode_btn.setChecked(enabled)
        self.auto_mode_btn.setText(
            f"⚡ {tr('auto_mode', self.lang)}"
            if enabled
            else f"✋ {tr('manual_mode', self.lang)}"
        )
        self.auto_mode_btn.blockSignals(False)

    def set_mic_hotkey_hint(self, hotkey: str) -> None:
        """Show the active microphone shortcut inside the mic button tooltip."""
        hk_line = f"\n全局快捷键：{hotkey}" if hotkey else ""
        self.mic_btn.setToolTip(
            "停止采集面试官音频，改为录制并识别你自己的麦克风语音；\n"
            "再次点击会结束发言，并把内容与之前识别的系统音频一起发给大模型"
            f"{hk_line}"
        )

    def set_answer_language(self, lang_code: str) -> None:
        """Select the answer language without emitting a change signal."""
        self.answer_lang_combo.blockSignals(True)
        idx = self.answer_lang_combo.findData(lang_code or "auto")
        self.answer_lang_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.answer_lang_combo.blockSignals(False)

    def set_listening_state(self, is_listening: bool) -> None:
        """Update start/stop button and microphone enablement."""
        self.start_btn.setChecked(is_listening)
        if is_listening:
            self.start_btn.setText(tr("stop", self.lang))
        else:
            self.start_btn.setText(tr("start", self.lang))

        # The microphone button is only meaningful while system audio runs
        if not is_listening:
            self.mic_btn.setChecked(False)
            self.mic_btn.setText(tr("mic_start", self.lang))
            self.device_combo.setEnabled(True)
        self.mic_btn.setEnabled(is_listening)

    def set_mic_state(self, is_active: bool) -> None:
        """Reflect whether the microphone capture phase is running."""
        self.mic_btn.setChecked(is_active)
        self.mic_btn.setText(
            tr("mic_stop", self.lang) if is_active else tr("mic_start", self.lang)
        )
        # While the microphone is being recorded the system-audio device is
        # irrelevant, and switching it mid-utterance would be ambiguous.
        self.device_combo.setEnabled(not is_active)

    def set_mic_enabled(self, enabled: bool) -> None:
        """Enable/disable the microphone button."""
        if not enabled:
            self.mic_btn.setChecked(False)
            self.mic_btn.setText(tr("mic_start", self.lang))
            self.device_combo.setEnabled(True)
        self.mic_btn.setEnabled(enabled)

    def set_output_device(self, endpoint_id, name: str = "") -> None:
        """Show the configured capture device without emitting a change."""
        self.device_combo.set_selection(endpoint_id, name)

    def set_status(self, text: str, color: str = "#888") -> None:
        """Update the status label (consistent 12px font size)."""
        self.status_label.setText(text)
        self.status_label.setStyleSheet(f"color: {color}; font-size: 12px;")

    def set_question(self, text: str) -> None:
        """Set the recognized question text."""
        self.question_text.setPlainText(text)

    # ── Streaming & History-aware Answer Display ──────────────

    def begin_streaming_answer(self, question: str = "") -> None:
        """Prepare the answer pane for an incoming streamed answer."""
        self._streaming_active = True
        self._streaming_buffer = ""
        self._streaming_question = question
        if not self._answer_locked:
            self.answer_text.clear()
            self.tabs.setCurrentIndex(1)

    def append_answer_chunk(self, chunk: str) -> None:
        """Append one streamed text delta smoothly."""
        if not chunk:
            return
        self._streaming_buffer += chunk
        if not self._answer_locked:
            cursor = self.answer_text.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            cursor.insertText(chunk)
            self.answer_text.setTextCursor(cursor)
            self.answer_text.ensureCursorVisible()

    def finalize_answer(self, text: str, question: str = "") -> None:
        """Commit a completed (streamed or non-streamed) answer to history."""
        self._streaming_active = False
        self._streaming_buffer = ""
        final_text = text or ""
        q_text = question or self._streaming_question or self.question_text.toPlainText().strip()

        entry = QAEntry(
            timestamp=datetime.now().strftime("%H:%M:%S"),
            question=q_text,
            answer=final_text,
        )
        self._qa_history.append(entry)

        if self._answer_locked:
            self._unread_while_locked += 1
        else:
            self._history_index = len(self._qa_history) - 1
            self.answer_text.setPlainText(final_text)
            self.tabs.setCurrentIndex(1)

        self._update_history_controls()
        self.answer_ready.emit(final_text)

    def set_answer(self, text: str) -> None:
        """Set a complete AI-generated answer (backwards-compatible entry)."""
        self.finalize_answer(text)

    def clear_qa_history(self) -> None:
        """Reset displayed answers and session history."""
        self._qa_history.clear()
        self._history_index = -1
        self._unread_while_locked = 0
        self._streaming_active = False
        self._streaming_buffer = ""
        self.answer_text.clear()
        self._update_history_controls()

    def _show_prev_answer(self) -> None:
        if self._history_index > 0:
            self._history_index -= 1
            self._render_history_entry(self._history_index)

    def _show_next_answer(self) -> None:
        if self._history_index < len(self._qa_history) - 1:
            self._history_index += 1
            if self._history_index == len(self._qa_history) - 1:
                self._unread_while_locked = 0
            self._render_history_entry(self._history_index)

    def _render_history_entry(self, index: int) -> None:
        if 0 <= index < len(self._qa_history):
            entry = self._qa_history[index]
            self.answer_text.setPlainText(entry.answer)
            if entry.question:
                self.question_text.setPlainText(entry.question)
        self._update_history_controls()

    def _update_history_controls(self) -> None:
        total = len(self._qa_history)
        current = (self._history_index + 1) if 0 <= self._history_index < total else 0
        suffix = f" (+{self._unread_while_locked}新)" if self._unread_while_locked else ""
        self.history_label.setText(f"{current} / {total}{suffix}")
        self.prev_answer_btn.setEnabled(self._history_index > 0)
        self.next_answer_btn.setEnabled(0 <= self._history_index < total - 1)

    def _adjust_answer_font(self, delta: int) -> None:
        self._answer_font_size = max(11, min(24, self._answer_font_size + delta))
        self._apply_answer_font()

    def _apply_answer_font(self) -> None:
        self.answer_text.setStyleSheet(
            f"font-size: {self._answer_font_size}px; line-height: 1.5;"
        )

    def set_audio_level(self, level: float) -> None:
        """Update audio level indicator (0-100)."""
        self.audio_level.setValue(int(min(level, 1.0) * 100))

    def append_transcript(self, text: str, tag: str = "") -> None:
        """Append one line to the bounded transcript log without full re-layout."""
        now = datetime.now().strftime("%H:%M:%S")
        line = f"[{now}] [{tag}] {text}" if tag else f"[{now}] {text}"
        self.transcript_text.appendPlainText(line)
        scrollbar = self.transcript_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _copy_answer(self) -> None:
        """Copy answer to clipboard."""
        QApplication.clipboard().setText(self.answer_text.toPlainText())
