"""Local SenseVoiceSmall STT engine powered by sherpa-onnx (Alibaba FunASR).

Purpose-built for ultra-low-latency (~30-80 ms on CPU) multilingual recognition
with elite Chinese + English code-switching and built-in ITN punctuation.
"""

from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Optional

import numpy as np

from core.stt.base import STTEngine
from core.stt.whisper_local import MODEL_DIR, configure_hf_ipv4_client

logger = logging.getLogger(__name__)

SENSEVOICE_REPO_ID = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
SENSEVOICE_DIR = MODEL_DIR / "sensevoice-small"
_MODEL_FILE = "model.int8.onnx"
_TOKENS_FILE = "tokens.txt"

_TAG_RE = re.compile(r"<\|[^|]+\|>")
_CJK_BOUNDARY_RE = re.compile(
    r"(?<=[\u3000-\u9fff\uf900-\ufaff\uff00-\uffef])"
    r"\s+"
    r"(?=[\u3000-\u9fff\uf900-\ufaff\uff00-\uffef])"
)
_CJK_PUNCT_SPACE_RE = re.compile(r"\s+([，。！？；：、）】》」』])")

_SENSEVOICE_SUPPORTED_LANGS = {"zh", "en", "ja", "ko", "yue"}


class SenseVoiceLocalEngine(STTEngine):
    """Local Alibaba FunASR SenseVoiceSmall (int8 ONNX) engine via sherpa-onnx.

    Highlights:
    - ~30-80 ms latency for a 3-5 s utterance on CPU (0 GPU VRAM used)
    - Trained heavily on Chinese + English + Japanese mixed speech
    - Built-in inverse text normalization (ITN) & automatic punctuation
    """

    def __init__(
        self,
        language: str = "auto",
        num_threads: int = 0,
        use_itn: bool = True,
        model_dir: Optional[Path] = None,
    ) -> None:
        self.default_language = (language or "auto").lower()
        self.num_threads = (
            num_threads
            if num_threads > 0
            else min(6, max(2, (os.cpu_count() or 4) // 4))
        )
        self.use_itn = use_itn
        self.model_dir = Path(model_dir) if model_dir else SENSEVOICE_DIR

        self._recognizer = None
        self._loaded = False
        self._loading = False
        self._init_failed = False
        self._last_language = "auto"
        self._init_lock = threading.Lock()
        self._transcribe_lock = threading.Lock()
        self._priority_lock = threading.Lock()
        self._final_waiting = 0

    @property
    def name(self) -> str:
        if self._loaded:
            return "SenseVoice-Small (local)"
        if self._loading:
            return "SenseVoice-Small (loading...)"
        return "SenseVoice-Small (not loaded)"

    @property
    def last_language(self) -> str:
        return self._last_language

    @property
    def is_ready_nonblocking(self) -> bool:
        return self._loaded and self._recognizer is not None

    @staticmethod
    def is_package_installed() -> bool:
        return importlib.util.find_spec("sherpa_onnx") is not None

    @classmethod
    def is_model_cached(cls, model_dir: Optional[Path] = None) -> bool:
        base = Path(model_dir) if model_dir else SENSEVOICE_DIR
        model_path = base / _MODEL_FILE
        tokens_path = base / _TOKENS_FILE
        try:
            return (
                model_path.exists()
                and model_path.stat().st_size > 10_000_000
                and tokens_path.exists()
                and tokens_path.stat().st_size > 100
            )
        except OSError:
            return False

    def is_available(self) -> bool:
        if self._recognizer is not None:
            return True
        if self._init_failed:
            return False
        return self._init_model()

    def preload(self) -> bool:
        """Load (and download if needed) SenseVoiceSmall on a background thread."""
        self._init_failed = False
        return self._init_model()

    def _ensure_model_files(self) -> tuple[Path, Path]:
        """Return local (model.int8.onnx, tokens.txt), downloading if absent."""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        model_path = self.model_dir / _MODEL_FILE
        tokens_path = self.model_dir / _TOKENS_FILE

        if self.is_model_cached(self.model_dir):
            return model_path, tokens_path

        configure_hf_ipv4_client()
        from huggingface_hub import hf_hub_download

        mirror_ep = os.environ.get(
            "HF_ENDPOINT", os.environ.get("HF_MIRROR", "")
        ).strip()
        endpoints: list[str] = []
        if mirror_ep:
            endpoints.append(mirror_ep)
        if "https://huggingface.co" not in endpoints:
            endpoints.append("https://huggingface.co")

        for fname, dst in ((_MODEL_FILE, model_path), (_TOKENS_FILE, tokens_path)):
            if dst.exists() and dst.stat().st_size > 0:
                continue
            last_err: Optional[Exception] = None
            cached: Optional[str] = None
            for ep in endpoints:
                try:
                    logger.info(
                        f"Downloading SenseVoiceSmall/{fname} from {ep}..."
                    )
                    cached = hf_hub_download(
                        repo_id=SENSEVOICE_REPO_ID,
                        filename=fname,
                        endpoint=ep,
                        cache_dir=str(MODEL_DIR),
                    )
                    break
                except Exception as e:
                    last_err = e
                    logger.warning(
                        f"SenseVoiceSmall/{fname} download via {ep} failed: {e}"
                    )
            if cached is None:
                raise RuntimeError(
                    f"Failed to download {fname} from all endpoints: {last_err}"
                )
            shutil.copy2(cached, dst)

        return model_path, tokens_path

    def _init_model(self) -> bool:
        with self._init_lock:
            if self._loaded and self._recognizer is not None:
                return True
            if self._init_failed:
                return False

            if not self.is_package_installed():
                logger.error(
                    "sherpa-onnx is not installed. Run: pip install sherpa-onnx"
                )
                self._init_failed = True
                return False

            self._loading = True
            try:
                import sherpa_onnx

                t0 = time.perf_counter()
                model_path, tokens_path = self._ensure_model_files()

                # Passing "" lets SenseVoice auto-detect among zh/en/ja/ko/yue
                # (which preserves English terms inside Chinese sentences well).
                sv_lang = (
                    self.default_language
                    if self.default_language in _SENSEVOICE_SUPPORTED_LANGS
                    else ""
                )

                self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=str(model_path),
                    tokens=str(tokens_path),
                    num_threads=self.num_threads,
                    sample_rate=16000,
                    provider="cpu",
                    language=sv_lang,
                    use_itn=self.use_itn,
                )
                self._loaded = True
                self._init_failed = False
                logger.info(
                    f"SenseVoiceSmall loaded in {(time.perf_counter() - t0) * 1000:.0f}ms "
                    f"(threads={self.num_threads}, lang='{sv_lang or 'auto'}')"
                )
                return True
            except Exception as e:
                self._loaded = False
                self._init_failed = True
                logger.error(f"Failed to initialize SenseVoiceSmall: {e}")
                return False
            finally:
                self._loading = False

    def _decode(self, audio: np.ndarray) -> tuple[str, str]:
        if self._recognizer is None:
            return "", "auto"
        samples = np.ascontiguousarray(audio, dtype=np.float32)
        stream = self._recognizer.create_stream()
        stream.accept_waveform(16000, samples)
        self._recognizer.decode_stream(stream)
        res = stream.result

        raw_text = getattr(res, "text", "") or ""
        text = _TAG_RE.sub("", raw_text)
        text = _CJK_BOUNDARY_RE.sub("", text)
        text = _CJK_PUNCT_SPACE_RE.sub(r"\1", text).strip()

        raw_lang = getattr(res, "lang", "") or ""
        lang = _TAG_RE.sub(lambda m: m.group(0)[2:-2], raw_lang).strip().lower()
        if lang not in _SENSEVOICE_SUPPORTED_LANGS:
            lang = (
                self.default_language
                if self.default_language in _SENSEVOICE_SUPPORTED_LANGS
                else "auto"
            )
        return text, lang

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
        if not self.is_ready_nonblocking:
            return ""
        with self._priority_lock:
            if self._final_waiting > 0:
                return ""
        if not self._transcribe_lock.acquire(blocking=False):
            return ""
        try:
            text, _ = self._decode(audio)
            return text
        except Exception as e:
            logger.debug(f"SenseVoice preview error: {e}")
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
        if not self.is_available():
            return "", "auto"

        with self._priority_lock:
            self._final_waiting += 1
        try:
            with self._transcribe_lock:
                text, lang = self._decode(audio)
            if text:
                self._last_language = lang
                logger.info(f"SenseVoice transcribed ({lang}): {text[:100]}...")
            return text, lang
        except Exception as e:
            logger.error(f"SenseVoice transcription failed: {e}")
            return "", "auto"
        finally:
            with self._priority_lock:
                self._final_waiting = max(0, self._final_waiting - 1)

    def unload(self) -> None:
        import gc
        with self._init_lock, self._transcribe_lock:
            self._recognizer = None
            self._loaded = False
            self._init_failed = False
        gc.collect()
        logger.info("SenseVoiceSmall unloaded")
