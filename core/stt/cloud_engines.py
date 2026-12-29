"""Cloud-based STT engines (OpenAI Whisper API and compatible endpoints)."""

import io
import logging
from typing import Optional
import wave

import numpy as np

from core.stt.base import STTEngine

logger = logging.getLogger(__name__)

# Whisper verbose_json returns full English language names; normalize to codes
_LANG_NAME_TO_CODE = {
    "chinese": "zh",
    "mandarin": "zh",
    "english": "en",
    "japanese": "ja",
    "korean": "ko",
    "german": "de",
    "french": "fr",
    "spanish": "es",
}


class OpenAIWhisperEngine(STTEngine):
    """OpenAI Whisper API (or OpenAI-compatible) cloud engine."""

    def __init__(
        self,
        api_key: str,
        language: str = "auto",
        base_url: str = "",
        sample_rate: int = 16000,
    ) -> None:
        self.api_key = api_key
        self.language = language
        self.base_url = base_url.strip()
        self.sample_rate = sample_rate
        self._client = None
        self._last_language = "auto"

    @property
    def name(self) -> str:
        return "OpenAI Whisper (cloud)"

    @property
    def last_language(self) -> str:
        return self._last_language

    def is_available(self) -> bool:
        return bool(self.api_key.strip())

    def _get_client(self):
        if self._client is None and self.api_key:
            from openai import OpenAI
            kwargs: dict = {"api_key": self.api_key, "timeout": 30.0}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs)
        return self._client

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
        client = self._get_client()
        if client is None:
            logger.error("OpenAI client not initialized (no API key)")
            return "", "auto"

        try:
            wav_data = self._audio_to_wav(audio, sample_rate=self.sample_rate)

            lang = language or self.language
            if lang == "auto":
                lang = None

            base_kwargs: dict = {
                "model": "whisper-1",
                "file": ("audio.wav", wav_data, "audio/wav"),
            }
            if lang:
                base_kwargs["language"] = lang
            if initial_prompt:
                base_kwargs["prompt"] = initial_prompt.strip()[:220]

            # Prefer verbose_json so we also recover detected language
            detected = lang or "auto"
            try:
                result = client.audio.transcriptions.create(
                    **base_kwargs,
                    response_format="verbose_json",
                )
                text = (getattr(result, "text", None) or "").strip()
                raw_lang = (getattr(result, "language", None) or "").strip().lower()
                if raw_lang:
                    detected = _LANG_NAME_TO_CODE.get(raw_lang, raw_lang)
            except Exception:
                # Fallback for compatible endpoints that only support text
                result = client.audio.transcriptions.create(
                    **base_kwargs,
                    response_format="text",
                )
                text = str(result).strip()

            if text:
                self._last_language = detected
                logger.info(
                    f"OpenAI Whisper transcribed ({detected}): {text[:100]}..."
                )
            return text, detected

        except Exception as e:
            logger.error(f"OpenAI Whisper transcription failed: {e}")
            return "", "auto"

    def _audio_to_wav(self, audio: np.ndarray, sample_rate: int = 16000) -> bytes:
        """Convert numpy float32 audio to 16-bit mono WAV bytes (with clipping)."""
        clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
        audio_int16 = (clipped * 32767.0).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(sample_rate)
            wf.writeframes(audio_int16.tobytes())
        buf.seek(0)
        return buf.read()
