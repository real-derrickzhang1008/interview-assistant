"""Local Whisper STT engine using faster-whisper with RTX/CUDA auto-discovery,
native hotwords boosting, and non-blocking fast preview mode.
"""

from __future__ import annotations

import importlib
import logging
import os
from pathlib import Path
import re
import sys
import threading
import time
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

# Common Whisper hallucinations emitted on silent/noise clips
_HALLUCINATION_EXACT = {
    "谢谢观看", "谢谢大家", "感谢收看", "感谢观看", "请不吝点赞",
    "字幕由", "字幕组", "ご視聴ありがとうございました", "ありがとうございました。",
    "mbc 뉴스", "thank you.", "thanks for watching.", "you",
}

# Keep Windows os.add_dll_directory handles alive for process lifetime
_DLL_DIR_HANDLES: list[object] = []
_CUDA_DLLS_REGISTERED = False
_CUDA_DLL_LOCK = threading.Lock()
_HF_IPV4_CONFIGURED = False
_HF_CLIENT_LOCK = threading.Lock()


def configure_hf_ipv4_client() -> None:
    """Prefer IPv4 for huggingface_hub downloads when no proxy is configured,
    avoiding Windows IPv6 TLS resets on model downloads.
    """
    global _HF_IPV4_CONFIGURED
    with _HF_CLIENT_LOCK:
        if _HF_IPV4_CONFIGURED:
            return
        try:
            import urllib.request
            if urllib.request.getproxies():
                _HF_IPV4_CONFIGURED = True
                return
            import httpx
            import huggingface_hub
            from huggingface_hub.utils._http import hf_request_event_hook

            def _ipv4_client_factory() -> httpx.Client:
                return httpx.Client(
                    transport=httpx.HTTPTransport(local_address="0.0.0.0"),
                    event_hooks={"request": [hf_request_event_hook]},
                    follow_redirects=True,
                    timeout=None,
                )

            huggingface_hub.set_client_factory(_ipv4_client_factory)
            _HF_IPV4_CONFIGURED = True
            logger.debug("Configured huggingface_hub to prefer IPv4")
        except Exception as e:
            logger.debug(f"Could not configure HF IPv4 client: {e}")


def register_nvidia_cuda_dlls() -> list[str]:
    """Discover pip-installed NVIDIA CUDA 12 DLL dirs (cublas/cudnn/nvrtc)
    and register them into Windows DLL search paths before CUDA init.
    """
    global _CUDA_DLLS_REGISTERED
    if sys.platform != "win32":
        return []

    with _CUDA_DLL_LOCK:
        if _CUDA_DLLS_REGISTERED:
            return []
        registered: list[str] = []
        for pkg in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_nvrtc"):
            try:
                mod = importlib.import_module(pkg)
                for base in getattr(mod, "__path__", ()):
                    bin_dir = os.path.join(base, "bin")
                    if os.path.isdir(bin_dir):
                        try:
                            handle = os.add_dll_directory(bin_dir)
                            _DLL_DIR_HANDLES.append(handle)
                        except OSError:
                            pass
                        cur_path = os.environ.get("PATH", "")
                        if bin_dir not in cur_path:
                            os.environ["PATH"] = (
                                bin_dir + os.pathsep + cur_path
                                if cur_path
                                else bin_dir
                            )
                        registered.append(bin_dir)
            except Exception:
                continue
        _CUDA_DLLS_REGISTERED = True
        if registered:
            logger.info(f"Registered NVIDIA CUDA DLL paths: {registered}")
        return registered


def _get_app_root() -> Path:
    """Get the application root directory (works in dev & PyInstaller builds)."""
    if getattr(sys, "_MEIPASS", None):
        return Path(sys._MEIPASS).parent
    return Path(__file__).parent.parent.parent


# Model storage directory
MODEL_DIR = _get_app_root() / "data" / "models"


def _get_hf_endpoint() -> str:
    """Get HuggingFace mirror URL from env vars (read at runtime)."""
    return os.environ.get("HF_ENDPOINT", os.environ.get("HF_MIRROR", ""))


def _is_hallucination(text: str, audio: np.ndarray) -> bool:
    """Filter classic Whisper silence hallucinations without dropping real speech."""
    clean = text.strip().lower()
    if not clean:
        return True
    if clean in _HALLUCINATION_EXACT:
        rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) > 0 else 0.0
        if rms < 0.008:
            return True
    return False


class WhisperLocalEngine(STTEngine):
    """faster-whisper local STT engine with GPU auto-acceleration, native
    ``hotwords`` beam-search boosting, and priority-preempted live preview.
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
        model_size: str = "large-v3-turbo",
        device: str = "auto",
        compute_type: str = "auto",
        default_language: str = "zh",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.default_language = default_language or "auto"
        self._model = None
        self._loaded = False
        self._loading = False
        self._init_failed = False  # Don't retry forever unless reset
        self._active_device = "cpu"
        self._active_compute = "int8"
        self._last_language = "auto"
        self._init_lock = threading.Lock()
        self._transcribe_lock = threading.Lock()
        # Priority counter: when >0, live previews yield immediately so final
        # utterance transcription never blocks behind speculative captions.
        self._priority_lock = threading.Lock()
        self._final_waiting = 0

    @property
    def name(self) -> str:
        dev_tag = self._active_device.upper() if self._loaded else "local"
        if self._loaded:
            return f"Whisper-{self.model_size} ({dev_tag})"
        if self._loading:
            return f"Whisper-{self.model_size} (loading...)"
        return f"Whisper-{self.model_size} (not loaded)"

    @property
    def last_language(self) -> str:
        return self._last_language

    @property
    def active_device(self) -> str:
        return self._active_device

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
        """Check that CUDA GPU AND required cuBLAS 12 runtime DLLs are usable."""
        register_nvidia_cuda_dlls()
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() <= 0:
                return False
        except Exception:
            return False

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

    @classmethod
    def get_cuda_status_text(cls) -> str:
        """Human-readable CUDA readiness summary for the Settings UI."""
        if cls._detect_cuda():
            return "✓ CUDA GPU 加速已就绪"
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0:
                return "⚠ 检测到 NVIDIA 显卡但缺 cublas64_12.dll（当前 CPU 模式）"
        except Exception:
            pass
        return "CPU 模式 (int8)"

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
            MODEL_DIR / f"models--mobiuslabsgmbh--faster-whisper-{safe}",
            MODEL_DIR / f"models--{safe}",
        ]
        # Also resolve official faster-whisper alias mapping (e.g. "turbo")
        try:
            from faster_whisper.utils import _MODELS
            repo = _MODELS.get(model_size)
            if repo:
                candidates.insert(0, MODEL_DIR / f"models--{repo.replace('/', '--')}")
        except Exception:
            pass

        for path in candidates:
            if (path / "snapshots").exists() and any((path / "snapshots").iterdir()):
                return True
        for path in MODEL_DIR.glob(f"models--*--*{safe}*"):
            if (path / "snapshots").exists() and any((path / "snapshots").iterdir()):
                return True
        return False

    def _model_cached_locally(self) -> bool:
        return self.is_model_cached(self.model_size)

    def _warmup_model(self) -> None:
        """Run one tiny dummy pass during preload so CUDA JIT kernels compile
        before the first real interview question arrives.
        """
        if self._model is None:
            return
        try:
            t0 = time.perf_counter()
            dummy = np.zeros(8000, dtype=np.float32)  # 0.5s silence
            lang = self._LANGUAGE_MAP.get(self.default_language, "zh") or "zh"
            segs, _ = self._model.transcribe(
                dummy,
                language=lang,
                beam_size=1,
                best_of=1,
                temperature=0.0,
                vad_filter=False,
                without_timestamps=True,
                condition_on_previous_text=False,
            )
            for _ in segs:
                pass
            logger.info(
                f"Whisper '{self.model_size}' warmup done in "
                f"{(time.perf_counter() - t0) * 1000:.0f}ms"
            )
        except Exception as e:
            logger.debug(f"Whisper warmup skipped: {e}")

    def _download_from_official_hub(self) -> Optional[str]:
        """Download Whisper model directly from https://huggingface.co bypassing
        any stale/redirecting HF_ENDPOINT mirror cached at module import time.
        """
        try:
            from faster_whisper.utils import _MODELS
            from huggingface_hub import snapshot_download

            repo_id = _MODELS.get(self.model_size, self.model_size)
            allow_patterns = [
                "config.json",
                "preprocessor_config.json",
                "model.bin",
                "tokenizer.json",
                "vocabulary.*",
            ]
            logger.info(
                f"Downloading Whisper '{self.model_size}' ({repo_id}) directly "
                "from https://huggingface.co..."
            )
            return snapshot_download(
                repo_id=repo_id,
                endpoint="https://huggingface.co",
                cache_dir=str(MODEL_DIR),
                allow_patterns=allow_patterns,
            )
        except Exception as e:
            logger.error(f"Direct HuggingFace download failed: {e}")
            return None

    def _init_model(self) -> bool:
        """Initialize the Whisper model (thread-safe). Returns True on success."""
        with self._init_lock:
            if self._loaded and self._model is not None:
                return True
            if self._init_failed:
                return False

            self._loading = True
            device = self.device
            try:
                register_nvidia_cuda_dlls()
                configure_hf_ipv4_client()
                from faster_whisper import WhisperModel

                compute = self.compute_type

                if device == "auto":
                    device = "cuda" if self._detect_cuda() else "cpu"

                if compute == "auto":
                    # int8_float16 on RTX GPUs uses ~half the VRAM and runs
                    # faster than fp16 with virtually identical accuracy.
                    compute = "int8_float16" if device == "cuda" else "int8"

                MODEL_DIR.mkdir(parents=True, exist_ok=True)
                cpu_threads = min(8, max(4, (os.cpu_count() or 4) // 2))

                logger.info(
                    f"Loading Whisper model '{self.model_size}' on {device} "
                    f"(compute={compute}, cpu_threads={cpu_threads})..."
                )
                hf_endpoint = _get_hf_endpoint()
                if hf_endpoint:
                    logger.info(f"Using HF mirror: {hf_endpoint}")

                common_kwargs = {
                    "device": device,
                    "compute_type": compute,
                    "download_root": str(MODEL_DIR),
                    "cpu_threads": cpu_threads,
                }

                if self._model_cached_locally():
                    try:
                        self._model = WhisperModel(
                            self.model_size,
                            local_files_only=True,
                            **common_kwargs,
                        )
                    except Exception as cache_err:
                        logger.warning(
                            f"Local cache incomplete ({cache_err}), "
                            f"falling back to download..."
                        )
                        local_dir = self._download_from_official_hub()
                        self._model = WhisperModel(
                            local_dir or self.model_size,
                            **common_kwargs,
                        )
                else:
                    logger.info(
                        "Model not found locally, downloading... "
                        "If download fails, set HF_ENDPOINT=https://hf-mirror.com"
                    )
                    try:
                        self._model = WhisperModel(
                            self.model_size,
                            **common_kwargs,
                        )
                    except Exception as dl_err:
                        # Mirrors like hf-mirror.com may 308-redirect overseas
                        # IPs without X-Repo-Commit; huggingface_hub caches
                        # ENDPOINT at import time, so call snapshot_download
                        # with explicit endpoint="https://huggingface.co".
                        logger.warning(
                            f"Download via default/mirror endpoint failed ({dl_err}); "
                            "retrying directly via https://huggingface.co..."
                        )
                        local_dir = self._download_from_official_hub()
                        if not local_dir:
                            raise
                        self._model = WhisperModel(
                            local_dir,
                            **common_kwargs,
                        )

                self._active_device = device
                self._active_compute = compute
                self._loaded = True
                self._init_failed = False
                logger.info(
                    f"Whisper model '{self.model_size}' loaded on {device} ({compute})"
                )

                # Pre-compile CUDA kernels while still on the background preload thread
                if device == "cuda":
                    with self._transcribe_lock:
                        self._warmup_model()

                return True

            except Exception as e:
                err_low = str(e).lower()
                is_download_err = any(
                    k in err_low
                    for k in ("hub", "connection", "local cache", "internet", "http")
                )
                # Only fall back to CPU if CUDA/compute actually failed (not download)
                if self.device == "auto" and device == "cuda" and not is_download_err:
                    logger.warning(
                        f"CUDA init failed ({e}); retrying local Whisper on CPU (int8)"
                    )
                    self.device = "cpu"
                    self.compute_type = "int8"
                    self._loading = False
                    self._model = None
                    self._loaded = False
                    self._init_failed = False
                    return self._init_cpu_fallback()

                self._loaded = False
                self._init_failed = True
                logger.error(f"Failed to load Whisper model: {e}")
                return False
            finally:
                self._loading = False

    def _init_cpu_fallback(self) -> bool:
        """Called inside `_init_lock` if CUDA initialization throws."""
        try:
            from faster_whisper import WhisperModel
            cpu_threads = min(8, max(4, (os.cpu_count() or 4) // 2))
            kwargs = {
                "device": "cpu",
                "compute_type": "int8",
                "download_root": str(MODEL_DIR),
                "cpu_threads": cpu_threads,
            }
            if self._model_cached_locally():
                kwargs["local_files_only"] = True
            self._model = WhisperModel(self.model_size, **kwargs)
            self._active_device = "cpu"
            self._active_compute = "int8"
            self._loaded = True
            self._init_failed = False
            logger.info(f"Whisper '{self.model_size}' loaded on CPU fallback (int8)")
            return True
        except Exception as e:
            self._loaded = False
            self._init_failed = True
            logger.error(f"Whisper CPU fallback also failed: {e}")
            return False

    def _resolve_lang(self, language: Optional[str]) -> Optional[str]:
        raw = language if language is not None else self.default_language
        if not raw:
            return None
        return self._LANGUAGE_MAP.get(raw.lower(), None)

    def _build_kwargs(
        self,
        *,
        language: Optional[str],
        initial_prompt: Optional[str],
        hotwords: Optional[str],
        fast_preview: bool,
    ) -> dict:
        lang = self._resolve_lang(language)
        if fast_preview:
            kwargs: dict = {
                "language": lang,
                "beam_size": 1,
                "best_of": 1,
                "temperature": 0.0,
                "vad_filter": False,
                "without_timestamps": True,
                "condition_on_previous_text": False,
            }
        else:
            # beam_size=2 on GPU gives crisp accuracy with hotword boosting in
            # ~120-200ms; beam_size=1 on CPU avoids multi-second stalls.
            beam = 2 if self._active_device == "cuda" else 1
            kwargs = {
                "language": lang,
                "beam_size": beam,
                "best_of": 1,
                "temperature": (0.0, 0.2),
                "vad_filter": False,
                "without_timestamps": True,
                "condition_on_previous_text": False,
            }

        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt.strip()[:280]
        if hotwords:
            kwargs["hotwords"] = hotwords.strip()[:450]
        return kwargs

    def _run_model(self, audio: np.ndarray, kwargs: dict) -> tuple[str, str]:
        if self._model is None:
            return "", "auto"
        try:
            segments, info = self._model.transcribe(audio, **kwargs)
        except TypeError:
            # Older faster-whisper builds without `hotwords`
            kwargs.pop("hotwords", None)
            segments, info = self._model.transcribe(audio, **kwargs)
        parts = [seg.text.strip() for seg in segments if seg.text.strip()]
        raw_text = " ".join(parts)
        text = _CJK_BOUNDARY_RE.sub("", raw_text).strip()
        detected_lang = (info.language if info and info.language else "auto")
        if _is_hallucination(text, audio):
            return "", detected_lang
        return text, detected_lang

    def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
        hotwords: Optional[str] = None,
    ) -> str:
        text, _ = self.transcribe_with_language(
            audio,
            language=language,
            initial_prompt=initial_prompt,
            hotwords=hotwords,
        )
        return text

    def transcribe_fast_preview(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
        hotwords: Optional[str] = None,
    ) -> str:
        """Greedy non-blocking preview; yields immediately if a final utterance
        is waiting so final STT is never delayed by live captions.
        """
        if not self.is_ready_nonblocking:
            return ""
        with self._priority_lock:
            if self._final_waiting > 0:
                return ""
        if not self._transcribe_lock.acquire(blocking=False):
            return ""
        try:
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            kwargs = self._build_kwargs(
                language=language,
                initial_prompt=initial_prompt,
                hotwords=hotwords,
                fast_preview=True,
            )
            text, _ = self._run_model(audio, kwargs)
            return text
        except Exception as e:
            logger.debug(f"Whisper fast preview failed: {e}")
            return ""
        finally:
            self._transcribe_lock.release()

    def transcribe_with_language(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
        hotwords: Optional[str] = None,
    ) -> tuple[str, str]:
        """Priority-scheduled final transcription returning ``(text, lang)``."""
        if not self.is_available():
            return "", "auto"

        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        with self._priority_lock:
            self._final_waiting += 1
        try:
            kwargs = self._build_kwargs(
                language=language,
                initial_prompt=initial_prompt,
                hotwords=hotwords,
                fast_preview=False,
            )
            with self._transcribe_lock:
                text, detected_lang = self._run_model(audio, kwargs)

            if text:
                self._last_language = detected_lang
                logger.info(
                    f"Whisper[{self._active_device}] transcribed "
                    f"({detected_lang}): {text[:100]}..."
                )
            return text, detected_lang

        except Exception as e:
            err_msg = str(e).lower()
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
                        audio,
                        language=language,
                        initial_prompt=initial_prompt,
                        hotwords=hotwords,
                    )
            logger.error(f"Whisper transcription failed: {e}")
            return "", "auto"
        finally:
            with self._priority_lock:
                self._final_waiting = max(0, self._final_waiting - 1)

    def unload(self) -> None:
        """Release the model from memory."""
        import gc
        with self._init_lock, self._transcribe_lock:
            self._model = None
            self._loaded = False
            self._init_failed = False
        gc.collect()
        logger.info("Whisper model unloaded")
