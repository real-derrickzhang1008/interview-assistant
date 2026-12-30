"""STT (Speech-to-Text) engine abstraction and router."""

from abc import ABC, abstractmethod
import logging
import threading
import time
from typing import Optional, Sequence

import numpy as np

from core.stt.glossary import apply_text_corrections

logger = logging.getLogger(__name__)


class STTEngine(ABC):
    """Abstract base class for speech-to-text engines."""

    @abstractmethod
    def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
        hotwords: Optional[str] = None,
    ) -> str:
        """Convert speech audio to text.

        Args:
            audio: 1D numpy array of float32 audio samples at 16kHz.
            language: Language code (e.g. 'zh', 'en', 'ja') or 'auto'.
            initial_prompt: Optional natural-language context hint.
            hotwords: Optional space-separated hotwords for beam-search boost.

        Returns:
            Transcribed text string (empty string on failure).
        """
        ...

    def transcribe_with_language(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
        hotwords: Optional[str] = None,
    ) -> tuple[str, str]:
        """Return ``(text, detected_language)`` atomically."""
        try:
            text = self.transcribe(
                audio, language, initial_prompt=initial_prompt, hotwords=hotwords
            )
        except TypeError:
            text = self.transcribe(audio, language, initial_prompt=initial_prompt)
        return text, getattr(self, "last_language", "auto")

    def transcribe_fast_preview(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
        hotwords: Optional[str] = None,
    ) -> str:
        """Low-latency live caption preview (yields to final passes)."""
        text, _ = self.transcribe_with_language(
            audio,
            language=language,
            initial_prompt=initial_prompt,
            hotwords=hotwords,
        )
        return text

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
    local-only fast live preview (zero cloud billing & zero lock contention),
    Whisper ``hotwords`` + ``initial_prompt`` injection, post-STT glossary
    correction, default recognition language hints, and latency telemetry.
    """

    def __init__(self) -> None:
        self._local_engine: Optional[STTEngine] = None
        self._cloud_engine: Optional[STTEngine] = None
        self._preferred_engine: str = "local"
        self._initial_prompt: str = ""
        self._hotwords: str = ""
        self._default_language: Optional[str] = None
        self._correction_rules: list[tuple[str, str]] = []
        self._last_language: str = "auto"
        self._last_latency_ms: float = 0.0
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
        """Set Whisper context prompt (thread-safe)."""
        with self._lock:
            self._initial_prompt = (prompt or "").strip()

    def set_hotwords(self, hotwords: str) -> None:
        """Set native faster-whisper hotwords string (thread-safe)."""
        with self._lock:
            self._hotwords = (hotwords or "").strip()

    def set_default_language(self, language: Optional[str]) -> None:
        """Set default STT recognition language ('auto'/None = detect)."""
        lang = (language or "").strip().lower()
        with self._lock:
            self._default_language = None if (not lang or lang == "auto") else lang

    def set_correction_rules(self, rules: Sequence[tuple[str, str]]) -> None:
        """Set user-defined post-STT replacement rules (thread-safe)."""
        with self._lock:
            self._correction_rules = list(rules)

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

    @property
    def last_latency_ms(self) -> float:
        """Elapsed inference time (ms) of the last final transcription."""
        with self._lock:
            return self._last_latency_ms

    def _snapshot_hints(
        self,
        language: Optional[str],
        initial_prompt: Optional[str],
        hotwords: Optional[str],
    ) -> tuple[Optional[str], Optional[str], Optional[str], list[tuple[str, str]]]:
        with self._lock:
            eff_lang = language if language is not None else self._default_language
            eff_prompt = (
                initial_prompt
                if initial_prompt is not None
                else (self._initial_prompt or None)
            )
            eff_hw = (
                hotwords
                if hotwords is not None
                else (self._hotwords or None)
            )
            rules = list(self._correction_rules)
        return eff_lang, eff_prompt, eff_hw, rules

    def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        *,
        allow_cloud_fallback: bool = True,
        initial_prompt: Optional[str] = None,
        hotwords: Optional[str] = None,
    ) -> str:
        """Transcribe audio using preferred engine first, then fallback."""
        text, _ = self.transcribe_with_language(
            audio,
            language=language,
            allow_cloud_fallback=allow_cloud_fallback,
            initial_prompt=initial_prompt,
            hotwords=hotwords,
        )
        return text

    def transcribe_with_language(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        *,
        allow_cloud_fallback: bool = True,
        initial_prompt: Optional[str] = None,
        hotwords: Optional[str] = None,
    ) -> tuple[str, str]:
        """Transcribe audio and return ``(text, detected_language)`` atomically."""
        # Respect test monkeypatches of router.transcribe
        if "transcribe" in self.__dict__:
            text = self.transcribe(audio, language)
            return text, self.last_language

        eff_lang, eff_prompt, eff_hw, rules = self._snapshot_hints(
            language, initial_prompt, hotwords
        )

        for label, engine in self._ordered_engines(allow_cloud=allow_cloud_fallback):
            if not engine.is_available():
                continue
            try:
                t0 = time.perf_counter()
                try:
                    text, lang = engine.transcribe_with_language(
                        audio,
                        eff_lang,
                        initial_prompt=eff_prompt,
                        hotwords=eff_hw,
                    )
                except TypeError:
                    # Compatibility with custom/legacy STTEngine subclasses
                    text, lang = engine.transcribe_with_language(
                        audio, eff_lang, initial_prompt=eff_prompt
                    )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if text.strip():
                    corrected = apply_text_corrections(text, rules)
                    with self._lock:
                        self._last_language = lang or "auto"
                        self._last_latency_ms = elapsed_ms
                    return corrected, (lang or "auto")
                with self._lock:
                    self._last_language = lang or "auto"
                    self._last_latency_ms = elapsed_ms
                logger.debug(f"{label.capitalize()} STT returned empty, trying next...")
            except Exception as e:
                logger.warning(f"{label.capitalize()} STT failed: {e}")

        if allow_cloud_fallback:
            logger.debug("All STT engines failed or returned empty")
        return "", "auto"

    def transcribe_preview(
        self, audio: np.ndarray, language: Optional[str] = None
    ) -> str:
        """Fast local-only live caption preview (never bills cloud STT)."""
        if "transcribe" in self.__dict__:
            return self.transcribe(audio, language)
        if self._preferred_engine == "cloud":
            return ""
        if self._local_engine is None or not self._local_engine.is_ready_nonblocking:
            return ""

        eff_lang, eff_prompt, eff_hw, rules = self._snapshot_hints(
            language, None, None
        )
        try:
            text = self._local_engine.transcribe_fast_preview(
                audio,
                language=eff_lang,
                initial_prompt=eff_prompt,
                hotwords=eff_hw,
            )
            return apply_text_corrections(text, rules) if text.strip() else ""
        except Exception as e:
            logger.debug(f"Preview STT failed: {e}")
            return ""
