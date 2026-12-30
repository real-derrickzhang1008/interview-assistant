"""Profile editor panel."""

import logging
import re
import threading

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QLineEdit, QTextEdit, QPushButton, QTabWidget,
    QFormLayout, QScrollArea, QMessageBox, QComboBox,
)
from PyQt6.QtCore import Qt, pyqtSignal

from core.profile.manager import Profile, ProfileManager
from utils.i18n import tr

logger = logging.getLogger(__name__)


class ProfilePanel(QWidget):
    """Left-side panel for editing personal profile and target JD."""

    profile_saved = pyqtSignal(object)  # emits Profile
    hotwords_changed = pyqtSignal(str)  # emits Whisper initial_prompt hotwords

    def __init__(self, language: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.lang = language
        self._manager = ProfileManager()
        self._current_profile: Profile | None = None
        self._dirty = False
        self._populating = False

        # Thread-safe snapshots read by background LLM / STT threads so they
        # never touch Qt widgets off the main thread.
        self._cache_lock = threading.Lock()
        self._cached_profile_text = ""
        self._cached_jd_text = ""
        self._cached_hotwords = ""
        self._cached_position = ""

        self._setup_ui()
        self._connect_change_signals()
        self._load_latest()

    def _setup_ui(self) -> None:
        """Build the profile editor UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # Header
        header = QLabel(tr("profile", self.lang))
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header_font = header.font()
        header_font.setPointSize(12)
        header_font.setBold(True)
        header.setFont(header_font)
        layout.addWidget(header)

        # Profile selector row
        selector_layout = QHBoxLayout()
        self.profile_combo = QComboBox()
        self.profile_combo.currentIndexChanged.connect(self._on_profile_selected)
        selector_layout.addWidget(self.profile_combo, stretch=1)

        new_btn = QPushButton("+")
        new_btn.setFixedWidth(36)
        new_btn.setToolTip("新建个人情报")
        new_btn.clicked.connect(self._new_profile)
        selector_layout.addWidget(new_btn)

        del_btn = QPushButton("−")
        del_btn.setFixedWidth(36)
        del_btn.setToolTip("删除当前个人情报")
        del_btn.clicked.connect(self._delete_profile)
        selector_layout.addWidget(del_btn)

        layout.addLayout(selector_layout)

        # Tab widget for structured vs free text
        self.tabs = QTabWidget()

        # Tab 1: Structured fields
        self.structured_tab = self._create_structured_tab()
        self.tabs.addTab(self.structured_tab, tr("basic_info", self.lang))

        # Tab 2: Target Company / Job Description (JD)
        self.jd_text = QTextEdit()
        self.jd_text.setPlaceholderText(
            "粘贴目标公司与岗位描述（JD）...\n"
            "例如：公司业务、岗位职责、技术栈要求、加分项、面试重点等。\n"
            "填写后 AI 回答会自动贴合岗位需求。"
        )
        self.tabs.addTab(self.jd_text, "岗位 JD")

        # Tab 3: Free text
        self.free_text = QTextEdit()
        self.free_text.setPlaceholderText(
            "输入任何有助于面试的额外信息...\n"
            "例如：个人优势、职业规划、特定行业知识等。"
        )
        self.tabs.addTab(self.free_text, tr("free_text", self.lang))

        layout.addWidget(self.tabs)

        # Save button
        btn_layout = QHBoxLayout()
        self.save_btn = QPushButton(tr("save_profile", self.lang))
        self.save_btn.clicked.connect(self._save_profile)
        btn_layout.addStretch()
        btn_layout.addWidget(self.save_btn)
        layout.addLayout(btn_layout)

    def _create_structured_tab(self) -> QWidget:
        """Create the structured profile fields tab."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        widget = QWidget()
        form = QFormLayout(widget)
        form.setContentsMargins(8, 8, 8, 8)
        form.setSpacing(8)

        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("你的姓名")
        form.addRow(tr("name", self.lang), self.name_input)

        self.position_input = QLineEdit()
        self.position_input.setPlaceholderText("如：前端工程师、产品经理")
        form.addRow(tr("desired_position", self.lang), self.position_input)

        self.skills_input = QLineEdit()
        self.skills_input.setPlaceholderText("用逗号分隔，如：Python, React, 项目管理")
        form.addRow(tr("skills", self.lang), self.skills_input)

        # Work experience
        form.addRow(QLabel(tr("work_experience", self.lang)))
        self.work_exp = QTextEdit()
        self.work_exp.setMaximumHeight(120)
        self.work_exp.setPlaceholderText(
            "公司名 | 职位 | 起止时间\n"
            "主要职责和成果...\n\n"
            "可添加多条经历"
        )
        form.addRow(self.work_exp)

        # Project experience
        form.addRow(QLabel(tr("project_experience", self.lang)))
        self.project_exp = QTextEdit()
        self.project_exp.setMaximumHeight(120)
        self.project_exp.setPlaceholderText(
            "项目名 | 角色 | 时间\n"
            "项目描述、技术栈、个人贡献...\n\n"
            "可添加多个项目"
        )
        form.addRow(self.project_exp)

        # Education
        form.addRow(QLabel(tr("education", self.lang)))
        self.education = QTextEdit()
        self.education.setMaximumHeight(100)
        self.education.setPlaceholderText(
            "学校 | 专业 | 学历 | 时间\n"
            "相关课程、荣誉等..."
        )
        form.addRow(self.education)

        scroll.setWidget(widget)
        return scroll

    def _connect_change_signals(self) -> None:
        """Keep the thread-safe cache and dirty flag synced with UI edits."""
        for line_edit in (self.name_input, self.position_input, self.skills_input):
            line_edit.textChanged.connect(self._on_field_edited)
        for text_edit in (
            self.work_exp, self.project_exp, self.education,
            self.jd_text, self.free_text,
        ):
            text_edit.textChanged.connect(self._on_field_edited)

    def _on_field_edited(self) -> None:
        self._refresh_cache()
        if not self._populating:
            self._dirty = True
            self.save_btn.setText(f"{tr('save_profile', self.lang)} *")

    def _refresh_cache(self) -> None:
        """Snapshot form fields into plain strings for worker threads."""
        parts = []

        name = self.name_input.text().strip()
        if name:
            parts.append(f"姓名: {name}")

        position = self.position_input.text().strip()
        if position:
            parts.append(f"期望职位: {position}")

        skills = self.skills_input.text().strip()
        if skills:
            parts.append(f"技能: {skills}")

        work = self.work_exp.toPlainText().strip()
        if work:
            parts.append(f"工作经历:\n{work}")

        projects = self.project_exp.toPlainText().strip()
        if projects:
            parts.append(f"项目经历:\n{projects}")

        edu = self.education.toPlainText().strip()
        if edu:
            parts.append(f"教育背景:\n{edu}")

        free = self.free_text.toPlainText().strip()
        if free:
            parts.append(f"补充信息:\n{free}")

        profile_text = "\n\n".join(parts)
        jd_text = self.jd_text.toPlainText().strip()

        # Build concise, deduplicated Whisper hotword prompt from position,
        # skills, project/company headers, and technical terms in JD.
        hotword_terms: list[str] = []
        seen_lower: set[str] = set()

        def _add_term(term: str) -> None:
            t = term.strip()
            if len(t) < 2 or len(t) > 32:
                return
            key = t.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                hotword_terms.append(t)

        if position:
            _add_term(position)
        if skills:
            for item in re.split(r"[,，、;；/]+", skills):
                _add_term(item)

        # Pull company/project titles (first segment before '|' on each block)
        for block in (projects, work):
            for line in block.splitlines():
                if "|" in line or "｜" in line:
                    head = re.split(r"[|｜]", line, maxsplit=1)[0]
                    _add_term(head)

        # Pull English/Katakana tech terms from JD (e.g. Kubernetes, マイクロサービス)
        if jd_text:
            for token in re.findall(
                r"[A-Za-z][A-Za-z0-9_.+#-]{1,24}|[\u30A0-\u30FFー]{3,16}",
                jd_text,
            ):
                _add_term(token)

        hotwords = ", ".join(hotword_terms[:40])[:360]

        with self._cache_lock:
            changed = (
                hotwords != self._cached_hotwords
                or position != self._cached_position
            )
            self._cached_profile_text = profile_text
            self._cached_jd_text = jd_text
            self._cached_hotwords = hotwords
            self._cached_position = position

        if changed:
            self.hotwords_changed.emit(hotwords)

    def _confirm_discard_if_dirty(self) -> bool:
        """Return True if it is safe to discard current unsaved edits."""
        if not self._dirty:
            return True
        reply = QMessageBox.question(
            self,
            "未保存的修改",
            "当前个人情报有未保存的修改，是否放弃这些修改？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _load_latest(self) -> None:
        """Load the most recently saved profile."""
        self._refresh_combo()
        profile = self._manager.get_latest()
        if profile:
            self._populate_form(profile)
        else:
            self._current_profile = None
            self._refresh_cache()

    def _refresh_combo(self) -> None:
        """Refresh the profile selector dropdown."""
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        profiles = self._manager.list_all()
        for p in profiles:
            label = p.name or f"Profile #{p.id}"
            self.profile_combo.addItem(label, p.id)
        self.profile_combo.blockSignals(False)

    def _on_profile_selected(self, index: int) -> None:
        """Handle profile selection from combo."""
        if index < 0:
            return
        profile_id = self.profile_combo.itemData(index)
        if self._current_profile and self._current_profile.id == profile_id:
            return
        if not self._confirm_discard_if_dirty():
            # Restore combo to current profile without re-triggering
            self.profile_combo.blockSignals(True)
            if self._current_profile and self._current_profile.id:
                prev = self.profile_combo.findData(self._current_profile.id)
                self.profile_combo.setCurrentIndex(prev)
            else:
                self.profile_combo.setCurrentIndex(-1)
            self.profile_combo.blockSignals(False)
            return
        if profile_id:
            profile = self._manager.get(profile_id)
            if profile:
                self._populate_form(profile)

    def _populate_form(self, profile: Profile) -> None:
        """Fill the form with profile data."""
        self._populating = True
        try:
            self._current_profile = profile
            self.name_input.setText(profile.name)
            self.position_input.setText(profile.desired_position)
            self.skills_input.setText(", ".join(profile.skills))
            self.work_exp.setPlainText(profile.work_experience)
            self.project_exp.setPlainText(profile.project_experience)
            self.education.setPlainText(profile.education)
            self.jd_text.setPlainText(profile.job_description)
            self.free_text.setPlainText(profile.free_text)
            self._dirty = False
            self.save_btn.setText(tr("save_profile", self.lang))
        finally:
            self._populating = False
        self._refresh_cache()
        logger.info(f"Loaded profile #{profile.id}")

    def _new_profile(self, *, force: bool = False) -> None:
        """Create a new blank profile."""
        if not force and not self._confirm_discard_if_dirty():
            return
        self._populating = True
        try:
            self._current_profile = None
            self.name_input.clear()
            self.position_input.clear()
            self.skills_input.clear()
            self.work_exp.clear()
            self.project_exp.clear()
            self.education.clear()
            self.jd_text.clear()
            self.free_text.clear()
            self.profile_combo.blockSignals(True)
            self.profile_combo.setCurrentIndex(-1)
            self.profile_combo.blockSignals(False)
            self._dirty = False
            self.save_btn.setText(tr("save_profile", self.lang))
        finally:
            self._populating = False
        self._refresh_cache()

    def _delete_profile(self) -> None:
        """Delete the current profile."""
        if self._current_profile and self._current_profile.id:
            reply = QMessageBox.question(
                self, "确认删除",
                "确定要删除这个个人情报吗？此操作不可撤销。",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._manager.delete(self._current_profile.id)
                self._current_profile = None
                self._dirty = False
                self._refresh_combo()
                latest = self._manager.get_latest()
                if latest:
                    self._populate_form(latest)
                    idx = self.profile_combo.findData(latest.id)
                    if idx >= 0:
                        self.profile_combo.blockSignals(True)
                        self.profile_combo.setCurrentIndex(idx)
                        self.profile_combo.blockSignals(False)
                else:
                    self._new_profile(force=True)

    def _save_profile(self) -> None:
        """Save profile data to database."""
        skills_text = self.skills_input.text().strip()
        skills = (
            [s.strip() for s in re.split(r"[,，、;；]+", skills_text) if s.strip()]
            if skills_text
            else []
        )

        profile = Profile(
            id=self._current_profile.id if self._current_profile else None,
            name=self.name_input.text().strip(),
            desired_position=self.position_input.text().strip(),
            skills=skills,
            work_experience=self.work_exp.toPlainText(),
            project_experience=self.project_exp.toPlainText(),
            education=self.education.toPlainText(),
            job_description=self.jd_text.toPlainText(),
            free_text=self.free_text.toPlainText(),
        )

        saved = self._manager.save(profile)
        self._current_profile = saved
        self._dirty = False
        self.save_btn.setText(tr("save_profile", self.lang))
        self._refresh_combo()
        # Select the saved profile in combo
        self.profile_combo.blockSignals(True)
        for i in range(self.profile_combo.count()):
            if self.profile_combo.itemData(i) == saved.id:
                self.profile_combo.setCurrentIndex(i)
                break
        self.profile_combo.blockSignals(False)

        self._refresh_cache()
        self.profile_saved.emit(saved)
        logger.info(f"Profile #{saved.id} saved")
        QMessageBox.information(self, "提示", "个人情报已保存")

    def get_profile_text(self) -> str:
        """Thread-safe snapshot of the formatted profile text for LLM calls."""
        with self._cache_lock:
            return self._cached_profile_text

    def get_job_description(self) -> str:
        """Thread-safe snapshot of the target company / job description."""
        with self._cache_lock:
            return self._cached_jd_text

    def get_hotwords(self) -> str:
        """Thread-safe snapshot of Whisper hotwords derived from the profile."""
        with self._cache_lock:
            return self._cached_hotwords

    def get_desired_position(self) -> str:
        """Thread-safe snapshot of target job position."""
        with self._cache_lock:
            return self._cached_position
