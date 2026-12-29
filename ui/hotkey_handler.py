"""Global hotkey handler using the keyboard library."""

import logging
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class HotkeyHandler:
    """Registers and manages one or more global hotkeys.

    Supports both the legacy single-hotkey API (``set_hotkey`` / ``register``)
    and additional named hotkeys (e.g. boss-key hide/show, mic toggle).
    """

    def __init__(self) -> None:
        self._hotkey: str = "ctrl+shift+a"
        self._callback: Optional[Callable[[], None]] = None
        self._running = False
        self._primary_handle: Any = None
        self._extra_handles: dict[str, Any] = {}

    def set_hotkey(self, hotkey: str) -> None:
        """Change the primary hotkey combination (e.g. 'ctrl+shift+a')."""
        was_running = self._running
        self._unregister_primary()
        self._hotkey = (hotkey or "").strip()
        if was_running and self._callback is not None:
            self.register(self._callback)

    def register(self, callback: Callable[[], None]) -> None:
        """Register the primary global hotkey."""
        self._callback = callback
        if self._running or not self._hotkey:
            return

        try:
            import keyboard
            self._primary_handle = keyboard.add_hotkey(
                self._hotkey, lambda: self._safe_invoke(self._callback, self._hotkey)
            )
            self._running = True
            logger.info(f"Hotkey '{self._hotkey}' registered")
        except ImportError:
            logger.warning(
                "keyboard library not available. "
                "Hotkeys will not work. Run: pip install keyboard"
            )
        except Exception as e:
            logger.error(f"Failed to register hotkey '{self._hotkey}': {e}")

    def register_named(
        self, name: str, hotkey: str, callback: Callable[[], None]
    ) -> None:
        """Register (or replace) an additional named global hotkey."""
        self.unregister_named(name)
        hotkey = (hotkey or "").strip()
        if not hotkey:
            return

        try:
            import keyboard
            handle = keyboard.add_hotkey(
                hotkey, lambda cb=callback, hk=hotkey: self._safe_invoke(cb, hk)
            )
            self._extra_handles[name] = handle
            logger.info(f"Hotkey [{name}] '{hotkey}' registered")
        except ImportError:
            logger.warning("keyboard library not available; skipping extra hotkey")
        except Exception as e:
            logger.error(f"Failed to register hotkey [{name}] '{hotkey}': {e}")

    def unregister_named(self, name: str) -> None:
        """Unregister a single named hotkey."""
        handle = self._extra_handles.pop(name, None)
        if handle is None:
            return
        try:
            import keyboard
            keyboard.remove_hotkey(handle)
        except Exception as e:
            logger.warning(f"Failed to unregister hotkey [{name}]: {e}")

    @staticmethod
    def _safe_invoke(callback: Optional[Callable[[], None]], label: str) -> None:
        if callback:
            try:
                callback()
            except Exception as e:
                logger.error(f"Hotkey '{label}' callback error: {e}")

    def _unregister_primary(self) -> None:
        if not self._running:
            return
        try:
            import keyboard
            if self._primary_handle is not None:
                keyboard.remove_hotkey(self._primary_handle)
            else:
                keyboard.remove_hotkey(self._hotkey)
        except Exception as e:
            logger.warning(f"Failed to unregister hotkey '{self._hotkey}': {e}")
        self._primary_handle = None
        self._running = False

    def unregister(self) -> None:
        """Unregister the primary and all named hotkeys."""
        self._unregister_primary()
        for name in list(self._extra_handles.keys()):
            self.unregister_named(name)

    @property
    def is_registered(self) -> bool:
        return self._running

    @property
    def current_hotkey(self) -> str:
        return self._hotkey
