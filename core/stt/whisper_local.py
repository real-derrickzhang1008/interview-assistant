"""Local Whisper STT engine using faster-whisper."""

import logging
import os
import re
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from core.stt.base import STTEngine

logger = logging.getLogger(__name__)

# Matches CJK characters so we don't insert awkward ASCII spaces between them
_CJK_BOUNDARY_RE = re.compile(
    r"(?<=[\u3000-\u9fff\uf900-\ufaff\uff00-\uffef])"
    r"\s+"
    r"(?=[\u3000-\u9fff\uf900-\ufaff\uff00-\uffef])"
)


def _get_app_root() -> Path:
    """Get the application root directory.

    Works both in development and when packaged by PyInstaller.
    """
    import sys
    # PyInstaller sets sys._MEIPASS to the _internal dir at runtime
    if getattr(sys, "_MEIPASS", None):
        # Packaged: _MEIPASS is _internal/, go up one level to app root
        return Path(sys._MEIPASS).parent
    # Development: go up from this file's location
    return Path(__file__).parent.parent.parent


# Model storage directory
MODEL_DIR = _get_app_root() / "data" / "models"


def _get_hf_endpoint() -> str:
    """Get HuggingFace mirror URL from env vars (read at runtime)."""
    return os.environ.get("HF_ENDPOINT", os.environ.get("HF_MIRROR", ""))


class WhisperLocalEngine(STTEngine):
    """faster-whisper based local speech-to-text engine.

    Supports all Whisper model sizes and runs on CPU or GPU (CUDA).

    To use a HuggingFace mirror (for users in China), set the environment
    variable before launching:
        set HF_ENDPOINT=https://hf-mirror.com
        python main.py
    """

    _LANGUAGE_MAP = {
        "en": "en",
        "zh": "zh",
        "ja": "ja",
        "ko": "ko",
        "de": "de",
        "fr": "fr",
        "es": "es",
        "auto": None,
    }

    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "auto",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None
        self._loaded = False
        self._loading = False
        self._init_failed = False  # Don't retry forever unless reset
        self._active_device = "cpu"
        self._last_language = "auto"
        self._init_lock = threading.Lock()
        self._transcribe_lock = threading.Lock()

    @property
    def name(self) -> str:
        if self._loaded:
            return f"Whisper-{self.model_size} (local)"
        if self._loading:
            return f"Whisper-{self.model_size} (loading...)"
        return f"Whisper-{self.model_size} (not loaded)"

    @property
    def last_language(self) -> str:
        return self._last_language

    @property
    def is_ready_nonblocking(self) -> bool:
        """True only if the model is already loaded in memory."""
        return self._loaded and self._model is not None

    def is_available(self) -> bool:
        if self._model is not None:
            return True
        if self._init_failed:
            return False
        return self._init_model()

    def preload(self) -> bool:
        """Load the model explicitly (intended to be run in a background thread)."""
        self._init_failed = False
        return self._init_model()

    @staticmethod
    def _detect_cuda() -> bool:
        """Check that CUDA GPU AND required cuBLAS runtime DLLs are usable.

        ``ctranslate2.get_cuda_device_count()`` can return >=1 whenever an
        NVIDIA driver is present even if CUDA 12 runtime DLLs (cublas64_12.dll)
        are missing — which would only explode later during ``transcribe()``.
        """
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() <= 0:
                return False
        except Exception:
            return False

        import sys
        if sys.platform == "win32":
            import ctypes
            for dll in ("cublas64_12.dll", "cublasLt64_12.dll"):
                try:
                    ctypes.WinDLL(dll)
                except OSError:
                    logger.info(
                        f"NVIDIA GPU detected, but {dll} is not installed; "
                        "using CPU (int8) for local Whisper"
                    )
                    return False
        return True

    @staticmethod
    def is_model_cached(model_size: str) -> bool:
        """Static helper: True when a local HuggingFace snapshot exists."""
        if not MODEL_DIR.exists():
            return False
        safe = (model_size or "").strip().replace("/", "--")
        if not safe:
            return False
        candidates = [
            MODEL_DIR / f"models--Systran--faster-whisper-{safe}",
            MODEL_DIR / f"models--{safe}",
        ]
        for path in candidates:
            if (path / "snapshots").exists() and any((path / "snapshots").iterdir()):
                return True
        for path in MODEL_DIR.glob(f"models--*--*{safe}*"):
            if (path / "snapshots").exists() and any((path / "snapshots").iterdir()):
                return True
        return False

    def _model_cached_locally(self) -> bool:
        """True when a HuggingFace snapshot for ``self.model_size`` exists."""
        return self.is_model_cached(self.model_size)

    def _init_model(self) -> bool:
        """Initialize the Whisper model (thread-safe). Returns True on success."""
        with self._init_lock:
            if self._loaded and self._model is not None:
                return True
            if self._init_failed:
                return False

            self._loading = True
            try:
                from faster_whisper import WhisperModel

                device = self.device
                compute = self.compute_type

                if device == "auto":
                    device = "cuda" if self._detect_cuda() else "cpu"

                if compute == "auto":
                    compute = "float16" if device == "cuda" else "int8"

                MODEL_DIR.mkdir(parents=True, exist_ok=True)

                logger.info(
                    f"Loading Whisper model '{self.model_size}' on {device} "
                    f"(compute={compute})..."
                )
                hf_endpoint = _get_hf_endpoint()
                if hf_endpoint:
                    logger.info(f"Using HF mirror: {hf_endpoint}")

                if self._model_cached_locally():
                    # Load straight from local cache first so offline or flaky
                    # network environments never stall or fail with WinError 10053.
                    try:
                        self._model = WhisperModel(
                            self.model_size,
                            device=device,
                            compute_type=compute,
                            download_root=str(MODEL_DIR),
                            local_files_only=True,
                        )
                    except Exception as cache_err:
                        logger.warning(
                            f"Local cache incomplete ({cache_err}), "
                            f"falling back to download..."
                        )
                        self._model = WhisperModel(
                            self.model_size,
                            device=device,
                            compute_type=compute,
                            download_root=str(MODEL_DIR),
                        )
                else:
                    logger.info(
                        "Model not found locally, downloading... "
                        "If download fails, set HF_ENDPOINT to a mirror, e.g.:\n"
                        "  set HF_ENDPOINT=https://hf-mirror.com\n"
                        "Or download the model manually to:\n"
                        f"  {MODEL_DIR}"
                    )
                    self._model = WhisperModel(
                        self.model_size,
                        device=device,
                        compute_type=compute,
                        download_root=str(MODEL_DIR),
                    )
                self._active_device = device
                self._loaded = True
                self._init_failed = False
                logger.info(f"Whisper model '{self.model_size}' loaded successfully")
                return True

            except Exception as e:
                self._loaded = False
                self._init_failed = True  # Prevent repeated download attempts
                logger.error(f"Failed to load Whisper model: {e}")
                logger.warning(
                    "Local Whisper STT is unavailable. The app will use cloud STT "
                    "if configured. To fix local model, ensure internet access to "
                    "HuggingFace or set a mirror:\n"
                    "  set HF_ENDPOINT=https://hf-mirror.com\n"
                    "  python main.py"
                )
                return False
            finally:
                self._loading = False

    def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
    ) -> str:
        text, _ = self.transcribe_with_language(
            audio, language=language, initial_prompt=initial_prompt
        )
        return text

    def transcribe_with_language(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
    ) -> tuple[str, str]:
        """Transcribe audio to text and return ``(text, detected_language)``."""
        if not self.is_available():
            return "", "auto"

        try:
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)

            lang = self._LANGUAGE_MAP.get(language, None) if language else None
            kwargs: dict = {
                "language": lang,
                "beam_size": 5,
                "vad_filter": True,
                "vad_parameters": dict(min_silence_duration_ms=500),
            }
            if initial_prompt:
                # Keep prompt short so Whisper stays focused on hotwords
                kwargs["initial_prompt"] = initial_prompt.strip()[:220]

            # Serialize CTranslate2 inference across preview and segment threads
            with self._transcribe_lock:
                if self._model is None:
                    return "", "auto"
                segments, info = self._model.transcribe(audio, **kwargs)
                parts = [segment.text.strip() for segment in segments if segment.text.strip()]

            raw_text = " ".join(parts)
            text = _CJK_BOUNDARY_RE.sub("", raw_text).strip()

            detected_lang = (info.language if info and info.language else "auto")
            if text:
                self._last_language = detected_lang
                logger.info(
                    f"Whisper transcribed ({detected_lang}): {text[:100]}..."
                )
            return text, detected_lang

        except Exception as e:
            err_msg = str(e).lower()
            # Safety net: if CUDA runtime fails mid-inference in auto mode,
            # transparently fall back to CPU (int8) and retry once.
            if (
                self.device == "auto"
                and self._active_device == "cuda"
                and any(k in err_msg for k in ("cublas", "cudnn", "cuda", "dll"))
            ):
                logger.warning(
                    f"CUDA inference failed ({e}); falling back to CPU (int8)"
                )
                self.device = "cpu"
                self.compute_type = "int8"
                self.unload()
                if self._init_model():
                    return self.transcribe_with_language(
                        audio, language=language, initial_prompt=initial_prompt
                    )
            logger.error(f"Whisper transcription failed: {e}")
            return "", "auto"

    def unload(self) -> None:
        """Release the model from memory."""
        import gc
        with self._init_lock, self._transcribe_lock:
            self._model = None
            self._loaded = False
            self._init_failed = False
        gc.collect()
        logger.info("Whisper model unloaded")
