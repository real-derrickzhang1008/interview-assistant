"""System tray icon for Interview Assistant using native PyQt6 QSystemTrayIcon.

Using Qt's own system tray icon guarantees every click/menu callback executes
directly on the Qt GUI thread — eliminating the cross-thread QWidget/QTimer
crashes that occurred when pystray ran callbacks from a worker thread.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import QMenu, QSystemTrayIcon

logger = logging.getLogger(__name__)


class TrayIcon:
    """Manages the native Qt system tray icon."""

    def __init__(self) -> None:
        self._tray: Optional[QSystemTrayIcon] = None
        self._menu: Optional[QMenu] = None
        self._running = False
        self._on_show: Optional[Callable[[], None]] = None
        self._on_quit: Optional[Callable[[], None]] = None

    def setup(
        self,
        on_show: Callable[[], None],
        on_quit: Callable[[], None],
    ) -> None:
        """Configure tray icon callbacks (invoked on the Qt main thread)."""
        self._on_show = on_show
        self._on_quit = on_quit

    def show(self) -> None:
        """Show the tray icon."""
        if self._running:
            return

        if not QSystemTrayIcon.isSystemTrayAvailable():
            logger.debug("System tray is not available on this platform")
            return

        try:
            tray = QSystemTrayIcon()
            tray.setIcon(self._create_icon())
            tray.setToolTip("面试助手")

            menu = QMenu()
            show_action = QAction("显示主窗口", menu)
            show_action.triggered.connect(self._on_show_window)
            menu.addAction(show_action)
            menu.addSeparator()

            quit_action = QAction("退出", menu)
            quit_action.triggered.connect(self._on_quit_app)
            menu.addAction(quit_action)

            tray.setContextMenu(menu)
            tray.activated.connect(self._on_activated)
            tray.show()

            self._tray = tray
            self._menu = menu
            self._running = True
            logger.info("Tray icon shown")
        except Exception as e:
            logger.error(f"Failed to create Qt tray icon: {e}")

    @staticmethod
    def _create_icon() -> QIcon:
        """Draw a crisp 64x64 microphone icon with QPainter."""
        size = 64
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#89b4fa"))

        # Capsule
        painter.drawRoundedRect(16, 8, 32, 36, 14, 14)
        # Stem
        painter.drawRoundedRect(28, 42, 8, 14, 4, 4)
        # Base
        painter.drawRoundedRect(16, 52, 32, 6, 3, 3)
        painter.end()

        return QIcon(pixmap)

    def hide(self) -> None:
        """Hide and release the tray icon."""
        if self._tray is not None:
            try:
                self._tray.hide()
                self._tray.deleteLater()
            except Exception as e:
                logger.warning(f"Error stopping tray icon: {e}")
            self._tray = None
        if self._menu is not None:
            try:
                self._menu.deleteLater()
            except Exception:
                pass
            self._menu = None
        if self._running:
            self._running = False
            logger.info("Tray icon hidden")

    def stop(self) -> None:
        """Alias for hide()."""
        self.hide()

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._on_show_window()

    def _on_show_window(self) -> None:
        if self._on_show:
            self._on_show()

    def _on_quit_app(self) -> None:
        self.hide()
        if self._on_quit:
            self._on_quit()

    @property
    def is_running(self) -> bool:
        return self._running
