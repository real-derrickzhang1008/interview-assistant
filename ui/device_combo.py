"""Playback-device picker shared by the main window and the settings dialog.

WASAPI loopback captures exactly one playback ("render") endpoint, and which
one Windows considers default is not always the endpoint a conferencing app
plays to — on many machines the same audio chip exposes separate "Speakers"
and "Headphones" endpoints, so capturing the wrong one yields silence. This
widget lets the user pin the endpoint explicitly.

The list is rebuilt every time the popup opens, so a freshly plugged-in
headset shows up immediately without needing a refresh button.
"""

from __future__ import annotations

import logging

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QComboBox, QWidget

from core.audio.capture import AudioCapture

logger = logging.getLogger(__name__)

#: Label of the "follow the system default" entry.
AUTO_LABEL = "自动（跟随系统默认播放设备）"
#: Label used when the stored endpoint is no longer attached.
UNAVAILABLE_TEMPLATE = "⚠ 上次选择：{}（当前不可用）"


class OutputDeviceComboBox(QComboBox):
    """Chooses which playback device is captured through WASAPI loopback."""

    #: Emitted when the user picks a device: (endpoint id or None, name)
    device_changed = pyqtSignal(object, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._selected_id: str | None = None
        self._name_hint: str = ""
        self._names: dict[str, str] = {}

        self.setToolTip(
            "选择采集哪个播放设备的声音（WASAPI 回环）。\n"
            "「自动」跟随 Windows 的默认播放设备；\n"
            "选定具体设备后固定不变，即使系统默认设备改变。"
        )
        # Keep the widget compact even when device names are long
        self.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.setMinimumContentsLength(16)
        self.setMaximumWidth(280)

        self.refresh()
        self.currentIndexChanged.connect(self._on_index_changed)

    # ── API ──────────────────────────────────────────────────────

    def set_selection(self, endpoint_id: str | None, name_hint: str = "") -> None:
        """Select ``endpoint_id`` (None = auto), remembering a name hint.

        The hint is only used to tell the user what they had chosen when that
        device is currently unavailable.
        """
        self._selected_id = endpoint_id or None
        self._name_hint = name_hint or ""
        self.refresh()

    def current_endpoint_id(self) -> str | None:
        """Selected endpoint id, or None when following the system default."""
        return self.currentData()

    def current_endpoint_name(self) -> str:
        """Display name of the selection ("" for the auto entry)."""
        endpoint_id = self.currentData()
        if not endpoint_id:
            return ""
        return self._names.get(endpoint_id, self._name_hint)

    def refresh(self) -> None:
        """Rebuild the item list from the currently attached devices."""
        endpoints = AudioCapture.list_render_endpoints()
        self._names = {ep.endpoint_id: ep.name for ep in endpoints}

        self.blockSignals(True)
        try:
            self.clear()
            self.addItem(AUTO_LABEL, None)
            for endpoint in endpoints:
                self.addItem(endpoint.label(), endpoint.endpoint_id)

            # Keep a stored-but-missing selection visible instead of silently
            # snapping to "auto" and looking like the choice was forgotten.
            if self._selected_id and self._selected_id not in self._names:
                self.addItem(
                    UNAVAILABLE_TEMPLATE.format(self._name_hint or "该设备"),
                    self._selected_id,
                )

            index = self.findData(self._selected_id)
            self.setCurrentIndex(index if index >= 0 else 0)
        finally:
            self.blockSignals(False)

        self._update_tooltip()

    # ── Qt overrides ─────────────────────────────────────────────

    def showPopup(self) -> None:
        # Devices may have been plugged or unplugged since the last look
        self.refresh()
        super().showPopup()

    # ── Internals ────────────────────────────────────────────────

    def _on_index_changed(self, index: int) -> None:
        if index < 0:
            return
        endpoint_id = self.itemData(index)
        self._selected_id = endpoint_id or None
        self._update_tooltip()
        name = self.current_endpoint_name() if endpoint_id else ""
        self.device_changed.emit(endpoint_id or None, name)

    def _update_tooltip(self) -> None:
        device = self.current_endpoint_name()
        state = device or "自动（跟随系统默认播放设备）"
        self.setToolTip(
            f"当前采集设备：{state}\n\n"
            "选择采集哪个播放设备的声音（WASAPI 回环）。\n"
            "「自动」跟随 Windows 的默认播放设备；\n"
            "选定具体设备后固定不变，即使系统默认设备改变。"
        )
