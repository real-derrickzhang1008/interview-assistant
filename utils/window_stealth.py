"""Windows screen-capture / screen-share stealth helper.

Uses Win32 ``SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`` so the
window remains visible on the user's physical display while being completely
hidden from Zoom/Teams/OBS screen sharing and screenshots (Windows 10 2004+ /
Windows 11).
"""

from __future__ import annotations

import ctypes
import logging
import sys

from PyQt6.QtWidgets import QApplication, QWidget

logger = logging.getLogger(__name__)

WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011


def is_stealth_supported() -> bool:
    """True when running on a real Windows desktop Qt platform."""
    if sys.platform != "win32":
        return False
    app = QApplication.instance()
    if app is None:
        return False
    # Offscreen test runs have no real Win32 HWND
    return app.platformName().lower() == "windows"


def apply_window_stealth(widget: QWidget, enabled: bool) -> bool:
    """Enable or disable screen-capture exclusion on ``widget``.

    Returns True if the Win32 call succeeded (or False when unsupported /
    failed). Never raises so UI flows stay resilient.
    """
    if not is_stealth_supported():
        return False

    try:
        hwnd = int(widget.winId())
        if not hwnd:
            return False

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        set_affinity = user32.SetWindowDisplayAffinity
        set_affinity.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        set_affinity.restype = ctypes.c_int

        affinity = WDA_EXCLUDEFROMCAPTURE if enabled else WDA_NONE
        ok = bool(set_affinity(ctypes.c_void_p(hwnd), affinity))
        if not ok:
            err = ctypes.get_last_error()
            logger.warning(
                f"SetWindowDisplayAffinity(enabled={enabled}) failed: winerr={err}"
            )
        else:
            logger.info(f"Window screen-capture stealth set to {enabled}")
        return ok
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Failed to toggle window stealth mode: {exc}")
        return False
