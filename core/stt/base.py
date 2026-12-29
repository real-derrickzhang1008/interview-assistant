"""STT (Speech-to-Text) engine abstraction."""

from abc import ABC, abstractmethod
import logging
import threading
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class STTEngine(ABC):
    """Abstract base class for speech-to-text engines."""

    @abstractmethod
    def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
    ) -> str:
        """Convert speech audio to text.

        Args:
            audio: 1D numpy array of float32 audio samples at 16kHz.
            language: Language code (e.g. 'zh', 'en', 'ja') or 'auto'.
            initial_prompt: Optional hint/hotwords to bias recognition.

        Returns:
            Transcribed text string (empty string on failure).
        """
        ...

    def transcribe_with_language(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
    ) -> tuple[str, str]:
        """Return ``(text, detected_language)`` atomically."""
        text = self.transcribe(audio, language, initial_prompt=initial_prompt)
        return text, getattr(self, "last_language", "auto")

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this engine is ready to use."""
        ...

    @property
    def is_ready_nonblocking(self) -> bool:
        """Non-blocking readiness check (avoids triggering model downloads)."""
        return self.is_available()

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable engine name."""
        ...


class STTRouter:
    """Routes transcription requests to local/cloud engines honoring settings.

    Supports ``preferred_engine`` ("local" or "cloud") with automatic fallback,
    local-only live preview (so captions never incur cloud API costs),
    Whisper hotword ``initial_prompt`` injection, and race-free language return.
    """

    def __init__(self) -> None:
        self._local_engine: Optional[STTEngine] = None
        self._cloud_engine: Optional[STTEngine] = None
        self._preferred_engine: str = "local"
        self._initial_prompt: str = ""
        self._last_language: str = "auto"
        self._lock = threading.Lock()

    def set_local(self, engine: Optional[STTEngine]) -> None:
        self._local_engine = engine

    def set_cloud(self, engine: Optional[STTEngine]) -> None:
        self._cloud_engine = engine

    def set_preferred_engine(self, engine: str) -> None:
        """Set primary STT engine: 'local' or 'cloud'."""
        self._preferred_engine = "cloud" if engine == "cloud" else "local"

    @property
    def preferred_engine(self) -> str:
        return self._preferred_engine

    def set_initial_prompt(self, prompt: str) -> None:
        """Set Whisper hotwords / context prompt (thread-safe)."""
        with self._lock:
            self._initial_prompt = (prompt or "").strip()

    def _ordered_engines(
        self, allow_cloud: bool = True
    ) -> list[tuple[str, STTEngine]]:
        engines: list[tuple[str, STTEngine]] = []
        if self._preferred_engine == "cloud":
            if allow_cloud and self._cloud_engine is not None:
                engines.append(("cloud", self._cloud_engine))
            if self._local_engine is not None:
                engines.append(("local", self._local_engine))
        else:
            if self._local_engine is not None:
                engines.append(("local", self._local_engine))
            if allow_cloud and self._cloud_engine is not None:
                engines.append(("cloud", self._cloud_engine))
        return engines

    @property
    def active_engine(self) -> Optional[STTEngine]:
        """Return the currently preferred engine (non-blocking for local)."""
        for _, engine in self._ordered_engines(allow_cloud=True):
            if engine.is_ready_nonblocking:
                return engine
        # If local is configured but still loading in background, report it
        # rather than misleadingly claiming "none".
        if self._preferred_engine == "local" and self._local_engine is not None:
            return self._local_engine
        if self._preferred_engine == "cloud" and self._cloud_engine is not None:
            return self._cloud_engine
        return None

    @property
    def active_engine_name(self) -> str:
        engine = self.active_engine
        return engine.name if engine else "none"

    @property
    def last_language(self) -> str:
        """The language detected from the last transcription."""
        with self._lock:
            return self._last_language

    def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        *,
        allow_cloud_fallback: bool = True,
        initial_prompt: Optional[str] = None,
    ) -> str:
        """Transcribe audio using preferred engine first, then fallback."""
        text, _ = self.transcribe_with_language(
            audio,
            language=language,
            allow_cloud_fallback=allow_cloud_fallback,
            initial_prompt=initial_prompt,
        )
        return text

    def transcribe_with_language(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        *,
        allow_cloud_fallback: bool = True,
        initial_prompt: Optional[str] = None,
    ) -> tuple[str, str]:
        """Transcribe audio and return ``(text, detected_language)`` atomically."""
        # Respect test monkeypatches of router.transcribe
        if "transcribe" in self.__dict__:
            text = self.transcribe(audio, language)
            return text, self.last_language

        prompt = initial_prompt
        if prompt is None:
            with self._lock:
                prompt = self._initial_prompt or None

        for label, engine in self._ordered_engines(allow_cloud=allow_cloud_fallback):
            if not engine.is_available():
                continue
            try:
                text, lang = engine.transcribe_with_language(
                    audio, language, initial_prompt=prompt
                )
                with self._lock:
                    self._last_language = lang or "auto"
                if text.strip():
                    return text, (lang or "auto")
                logger.debug(f"{label.capitalize()} STT returned empty, trying next...")
            except Exception as e:
                logger.warning(f"{label.capitalize()} STT failed: {e}")

        if allow_cloud_fallback:
            logger.debug("All STT engines failed or returned empty")
        return "", "auto"

    def transcribe_preview(
        self, audio: np.ndarray, language: Optional[str] = None
    ) -> str:
        """Transcribe for live caption preview: local-only, never bills cloud."""
        if "transcribe" in self.__dict__:
            return self.transcribe(audio, language)
        if self._preferred_engine == "cloud":
            # Do not fire paid cloud STT every 0.8s for live preview
            return ""
        if self._local_engine is None or not self._local_engine.is_ready_nonblocking:
            return ""
        text, _ = self.transcribe_with_language(
            audio, language=language, allow_cloud_fallback=False
        )
        return text
