"""Voice Activity Detection (VAD) — neural Silero VAD and pure-Python Energy VAD.

``SileroVAD`` reuses the Silero v5 ONNX model already bundled inside
``faster-whisper`` (via ``onnxruntime``) in stateful streaming mode (~0.2 ms per
32 ms frame on CPU), giving crisp speech/silence boundaries that let us safely
cut ``silence_timeout`` from 1.5s down to ~0.45–0.55s without false triggers.

``EnergyVAD`` remains available as a zero-dependency fallback and for non-16kHz
streams.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SpeechSegment:
    """A detected speech segment."""

    audio: np.ndarray       # Audio data (float32, mono)
    start_time: float       # Start time relative to stream (seconds)
    end_time: float         # End time relative to stream (seconds)
    is_speech: bool = True  # True if this segment contains speech


class EnergyVAD:
    """Energy-based Voice Activity Detector.

    Tracks the noise floor adaptively and classifies each frame
    as speech or silence based on RMS energy.

    Segmentation logic:
    - Speech starts when energy exceeds threshold for N consecutive frames
    - Speech ends when energy drops below threshold for silence_timeout seconds
    - Segments shorter than min_duration are discarded
    """

    # Frames must be 10ms, 20ms, or 30ms at 16000Hz for webrtcvad compatibility
    FRAME_DURATION = 0.02  # 20ms frames

    #: The adaptive noise floor never drops below this, so the threshold can
    #: not collapse to zero on a perfectly silent (or stale) input.
    MIN_NOISE_FLOOR = 0.0001
    #: Trailing silence kept at the end of a finalized segment (seconds).
    #: Trimming the remaining silence_timeout tail speeds up STT and avoids
    #: end-of-audio hallucinations.
    TRAILING_SILENCE_KEEP = 0.16

    def __init__(
        self,
        sample_rate: int = 16000,
        sensitivity: int = 2,       # 0=most sensitive, 3=least
        silence_timeout: float = 0.55,  # seconds of silence to end segment
        min_speech_duration: float = 0.4,  # minimum segment in seconds
        speech_start_frames: int = 4,  # consecutive frames to confirm start
    ) -> None:
        self.sample_rate = sample_rate
        self.silence_timeout = silence_timeout
        self.min_speech_duration = min_speech_duration
        self.speech_start_frames = speech_start_frames

        # Instance attribute (never mutate class-level state across instances)
        self.FRAME_SAMPLES = int(sample_rate * self.FRAME_DURATION)

        # Energy threshold multiplier (higher = less sensitive)
        # sensitivity 0 → 1.3x, 1 → 1.8x, 2 → 2.5x, 3 → 3.5x
        self._threshold_multipliers = [1.3, 1.8, 2.5, 3.5]
        self._threshold_mult = self._threshold_multipliers[
            max(0, min(sensitivity, 3))
        ]

        # Noise floor tracking (adaptive)
        self._noise_floor = 0.001      # Initial noise estimate
        self._noise_alpha = 0.95       # Smoothing factor for noise
        self._speech_alpha = 0.99      # Smoothing factor for speech

        # State tracking
        self._is_speaking = False
        self._speech_buffer: list[np.ndarray] = []
        self._pre_roll: list[np.ndarray] = []  # up to 4 silence frames before speech
        self._remainder: np.ndarray = np.zeros(0, dtype=np.float32)
        self._speech_start_time: float = 0.0
        self._silence_frames: int = 0
        self._speech_frames: int = 0    # Confirm speech start
        self._total_frames: int = 0
        self._last_prob: float = 0.0

        # Callback
        self._on_segment: Optional[Callable[[SpeechSegment], None]] = None

    @property
    def engine_name(self) -> str:
        return "energy"

    def configure(
        self,
        sensitivity: int,
        silence_timeout: float,
        min_speech_duration: float,
    ) -> None:
        """Hot-update VAD parameters without tearing down the detector."""
        self._threshold_mult = self._threshold_multipliers[
            max(0, min(sensitivity, 3))
        ]
        self.silence_timeout = silence_timeout
        self.min_speech_duration = min_speech_duration

    def set_segment_callback(
        self, callback: Callable[[SpeechSegment], None]
    ) -> None:
        """Set callback invoked when a speech segment ends."""
        self._on_segment = callback

    @property
    def noise_floor(self) -> float:
        return self._noise_floor

    @property
    def threshold(self) -> float:
        """Current speech-detection threshold in RMS terms."""
        return max(self._noise_floor, self.MIN_NOISE_FLOOR) * self._threshold_mult

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    @property
    def last_speech_prob(self) -> float:
        return self._last_prob

    @property
    def current_speech_duration(self) -> float:
        """Duration in seconds of the currently buffered utterance."""
        if not self._is_speaking or not self._speech_buffer:
            return 0.0
        return len(self._speech_buffer) * self.FRAME_DURATION

    def get_current_speech_audio(self, max_seconds: float = 12.0) -> np.ndarray:
        """Return a snapshot of the in-progress utterance audio for live preview.

        Returns an empty array when not currently in speech. Capped at the most
        recent ``max_seconds`` so preview inference time stays strictly bounded.
        """
        if not self._is_speaking or not self._speech_buffer:
            return np.zeros(0, dtype=np.float32)
        max_frames = max(1, int(round(max_seconds / self.FRAME_DURATION)))
        frames = list(self._speech_buffer[-max_frames:])
        if not frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(frames)

    def reset(self) -> None:
        """Reset VAD state."""
        self._is_speaking = False
        self._speech_buffer.clear()
        self._pre_roll.clear()
        self._remainder = np.zeros(0, dtype=np.float32)
        self._speech_start_time = 0.0
        self._silence_frames = 0
        self._speech_frames = 0
        self._noise_floor = 0.001
        self._last_prob = 0.0

    def process_audio(self, audio: np.ndarray) -> list[SpeechSegment]:
        """Process a chunk of audio and return any completed speech segments.

        Args:
            audio: 1D numpy array of float32 samples.

        Returns:
            List of completed SpeechSegment objects (usually 0 or 1).
            Also invokes the segment callback if set.
        """
        segments: list[SpeechSegment] = []

        if audio is None or len(audio) == 0:
            return segments

        # Prepend any leftover sub-frame samples from the previous call
        if len(self._remainder) > 0:
            audio = np.concatenate([self._remainder, audio])

        # Split into exact frames and keep trailing partial frame
        n_frames = len(audio) // self.FRAME_SAMPLES
        consumed = n_frames * self.FRAME_SAMPLES
        self._remainder = (
            audio[consumed:].copy()
            if consumed < len(audio)
            else np.zeros(0, dtype=np.float32)
        )

        if n_frames == 0:
            return segments

        silence_frames_needed = max(
            1, int(round(self.silence_timeout / self.FRAME_DURATION))
        )

        for i in range(n_frames):
            start = i * self.FRAME_SAMPLES
            end = start + self.FRAME_SAMPLES
            frame = audio[start:end]
            self._total_frames += 1

            rms = float(np.sqrt(np.mean(frame ** 2)))

            # Calculate dynamic threshold
            effective_floor = max(self._noise_floor, self.MIN_NOISE_FLOOR)
            threshold = effective_floor * self._threshold_mult

            if rms > threshold:
                self._last_prob = 1.0
                # ── Speech frame ──
                self._silence_frames = 0
                self._speech_frames += 1

                if not self._is_speaking:
                    self._speech_buffer.append(frame.copy())
                    if self._speech_frames >= self.speech_start_frames:
                        # Prepend brief pre-roll so soft initial consonants
                        # are not clipped off
                        if self._pre_roll:
                            self._speech_buffer = self._pre_roll + self._speech_buffer
                            self._pre_roll = []
                        self._is_speaking = True
                        self._speech_start_time = (
                            (self._total_frames - self._speech_frames)
                            * self.FRAME_DURATION
                        )
                        logger.info(
                            f"🔊 Speech started at {self._speech_start_time:.2f}s "
                            f"(rms={rms:.4f}, threshold={threshold:.4f}, "
                            f"floor={self._noise_floor:.5f})"
                        )
                else:
                    self._speech_buffer.append(frame.copy())

                # NOTE: Do NOT update noise floor during speech.

            else:
                self._last_prob = 0.0
                # ── Silence frame ──
                self._speech_frames = 0

                if self._is_speaking:
                    self._speech_buffer.append(frame.copy())
                    self._silence_frames += 1

                    if self._silence_frames >= silence_frames_needed:
                        segment = self._finalize_segment(
                            trailing_silence_frames=self._silence_frames
                        )
                        if segment is not None:
                            segments.append(segment)
                            if self._on_segment:
                                try:
                                    self._on_segment(segment)
                                except Exception as e:
                                    logger.error(f"Segment callback error: {e}")
                        self._is_speaking = False
                        self._speech_buffer.clear()
                        self._silence_frames = 0
                        logger.info(
                            f"🔇 Speech ended at "
                            f"{self._total_frames * self.FRAME_DURATION:.2f}s"
                        )
                else:
                    # Discard aborted short noise spikes (< speech_start_frames)
                    if self._speech_buffer:
                        self._speech_buffer.clear()
                    self._pre_roll.append(frame.copy())
                    if len(self._pre_roll) > 4:
                        self._pre_roll.pop(0)

                # Update noise floor only during silence
                self._noise_floor = (
                    self._noise_alpha * self._noise_floor
                    + (1 - self._noise_alpha) * rms
                )

        return segments

    def flush(self) -> Optional[SpeechSegment]:
        """Force-flush any in-progress speech segment."""
        if self._is_speaking and len(self._speech_buffer) > 0:
            segment = self._finalize_segment(
                trailing_silence_frames=self._silence_frames
            )
            self._is_speaking = False
            self._speech_buffer.clear()
            self._silence_frames = 0
            return segment
        return None

    def _finalize_segment(
        self, trailing_silence_frames: int = 0
    ) -> Optional[SpeechSegment]:
        """Build a SpeechSegment from the current speech buffer."""
        if not self._speech_buffer:
            return None

        total_frames = len(self._speech_buffer)
        active_frames = max(0, total_frames - trailing_silence_frames)
        speech_duration = active_frames * self.FRAME_DURATION

        # Filter out segments whose actual speech is too short
        if speech_duration < self.min_speech_duration:
            logger.debug(
                f"Discarding short segment ({speech_duration:.2f}s speech < "
                f"{self.min_speech_duration}s)"
            )
            return None

        # Keep a short trailing silence cushion instead of the entire
        # silence_timeout tail (speeds up STT and prevents hallucinations)
        keep_tail = int(round(self.TRAILING_SILENCE_KEEP / self.FRAME_DURATION))
        if trailing_silence_frames > keep_tail:
            trim = trailing_silence_frames - keep_tail
            frames_to_keep = self._speech_buffer[:-trim]
        else:
            frames_to_keep = self._speech_buffer

        audio = np.concatenate(frames_to_keep)
        duration = len(audio) / self.sample_rate
        end_time = self._speech_start_time + duration
        return SpeechSegment(
            audio=audio,
            start_time=self._speech_start_time,
            end_time=end_time,
            is_speech=True,
        )


class SileroVAD:
    """Stateful neural Voice Activity Detector powered by bundled Silero ONNX.

    Processes 512-sample (32 ms at 16 kHz) frames while preserving the ONNX
    LSTM hidden state ``(h, c)`` and 64-sample context window across calls.
    Takes ~0.2 ms per frame on CPU, ignores keyboard clicks / background hum /
    breathing, and enables aggressive ``silence_timeout`` (0.40–0.55 s) for
    sub-0.5 s real-time recognition.
    """

    FRAME_SAMPLES = 512          # 32 ms at 16 kHz (Silero v5 window)
    CONTEXT_SAMPLES = 64         # 4 ms right-context overlap required by Silero v5
    FRAME_DURATION = 512 / 16000.0
    TRAILING_SILENCE_KEEP = 0.16
    PRE_ROLL_FRAMES = 5          # ~160 ms pre-roll to preserve initial consonants

    # Sensitivity 0..3 -> speech probability threshold
    _PROB_THRESHOLDS = [0.25, 0.38, 0.50, 0.65]

    def __init__(
        self,
        sample_rate: int = 16000,
        sensitivity: int = 2,
        silence_timeout: float = 0.55,
        min_speech_duration: float = 0.4,
        speech_start_frames: int = 2,
        max_speech_duration: float = 25.0,
    ) -> None:
        if sample_rate != 16000:
            raise ValueError("SileroVAD requires 16000 Hz audio")

        from faster_whisper.vad import get_vad_model

        self._model = get_vad_model()
        self._session = self._model.session

        self.sample_rate = sample_rate
        self.silence_timeout = silence_timeout
        self.min_speech_duration = min_speech_duration
        self.speech_start_frames = speech_start_frames
        self.max_speech_duration = max_speech_duration

        self._prob_threshold = self._PROB_THRESHOLDS[max(0, min(sensitivity, 3))]

        # Streaming ONNX LSTM state
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.CONTEXT_SAMPLES, dtype=np.float32)

        # Segmentation state
        self._is_speaking = False
        self._speech_buffer: list[np.ndarray] = []
        self._pre_roll: list[np.ndarray] = []
        self._remainder: np.ndarray = np.zeros(0, dtype=np.float32)
        self._speech_start_time: float = 0.0
        self._silence_frames: int = 0
        self._speech_frames: int = 0
        self._total_frames: int = 0
        self._last_prob: float = 0.0
        self._noise_floor: float = 0.001

        self._on_segment: Optional[Callable[[SpeechSegment], None]] = None

    @property
    def engine_name(self) -> str:
        return "silero"

    def configure(
        self,
        sensitivity: int,
        silence_timeout: float,
        min_speech_duration: float,
    ) -> None:
        """Hot-update VAD parameters."""
        self._prob_threshold = self._PROB_THRESHOLDS[max(0, min(sensitivity, 3))]
        self.silence_timeout = silence_timeout
        self.min_speech_duration = min_speech_duration

    def set_segment_callback(
        self, callback: Callable[[SpeechSegment], None]
    ) -> None:
        self._on_segment = callback

    @property
    def noise_floor(self) -> float:
        return self._noise_floor

    @property
    def threshold(self) -> float:
        """Speech probability threshold (0..1)."""
        return self._prob_threshold

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    @property
    def last_speech_prob(self) -> float:
        return self._last_prob

    @property
    def current_speech_duration(self) -> float:
        if not self._is_speaking or not self._speech_buffer:
            return 0.0
        return len(self._speech_buffer) * self.FRAME_DURATION

    def get_current_speech_audio(self, max_seconds: float = 12.0) -> np.ndarray:
        """Return in-progress utterance audio for low-latency live preview."""
        if not self._is_speaking or not self._speech_buffer:
            return np.zeros(0, dtype=np.float32)
        max_frames = max(1, int(round(max_seconds / self.FRAME_DURATION)))
        frames = list(self._speech_buffer[-max_frames:])
        if not frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(frames)

    def reset(self) -> None:
        """Reset neural LSTM states and speech buffers."""
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.CONTEXT_SAMPLES, dtype=np.float32)
        self._is_speaking = False
        self._speech_buffer.clear()
        self._pre_roll.clear()
        self._remainder = np.zeros(0, dtype=np.float32)
        self._speech_start_time = 0.0
        self._silence_frames = 0
        self._speech_frames = 0
        self._last_prob = 0.0

    def _infer_frame_prob(self, frame: np.ndarray) -> float:
        """Run one stateful 512-sample Silero ONNX step."""
        inp = np.concatenate([self._context, frame]).reshape(1, -1).astype(np.float32)
        self._context = frame[-self.CONTEXT_SAMPLES:].copy()
        out, self._h, self._c = self._session.run(
            None,
            {"input": inp, "h": self._h, "c": self._c},
        )
        return float(out.flat[0])

    def process_audio(self, audio: np.ndarray) -> list[SpeechSegment]:
        """Process audio samples and emit completed speech segments."""
        segments: list[SpeechSegment] = []

        if audio is None or len(audio) == 0:
            return segments

        audio = np.asarray(audio, dtype=np.float32)
        if len(self._remainder) > 0:
            audio = np.concatenate([self._remainder, audio])

        n_frames = len(audio) // self.FRAME_SAMPLES
        consumed = n_frames * self.FRAME_SAMPLES
        self._remainder = (
            audio[consumed:].copy()
            if consumed < len(audio)
            else np.zeros(0, dtype=np.float32)
        )

        if n_frames == 0:
            return segments

        silence_frames_needed = max(
            1, int(round(self.silence_timeout / self.FRAME_DURATION))
        )
        max_frames_limit = (
            int(round(self.max_speech_duration / self.FRAME_DURATION))
            if self.max_speech_duration and self.max_speech_duration > 0
            else 0
        )
        # Hysteresis: once speaking, require probability to drop below a lower
        # floor before counting frames as silence so brief pauses mid-word don't
        # chop sentences prematurely.
        neg_threshold = max(0.15, self._prob_threshold - 0.15)

        for i in range(n_frames):
            start = i * self.FRAME_SAMPLES
            frame = audio[start:start + self.FRAME_SAMPLES]
            self._total_frames += 1

            prob = self._infer_frame_prob(frame)
            self._last_prob = prob

            is_voice = (
                prob >= neg_threshold if self._is_speaking else prob >= self._prob_threshold
            )

            if is_voice:
                self._silence_frames = 0
                self._speech_frames += 1

                if not self._is_speaking:
                    self._speech_buffer.append(frame.copy())
                    if self._speech_frames >= self.speech_start_frames:
                        if self._pre_roll:
                            self._speech_buffer = self._pre_roll + self._speech_buffer
                            self._pre_roll = []
                        self._is_speaking = True
                        self._speech_start_time = (
                            (self._total_frames - self._speech_frames)
                            * self.FRAME_DURATION
                        )
                        logger.info(
                            f"🔊 Silero speech started at {self._speech_start_time:.2f}s "
                            f"(prob={prob:.2f}, thr={self._prob_threshold:.2f})"
                        )
                else:
                    self._speech_buffer.append(frame.copy())
            else:
                self._speech_frames = 0

                if self._is_speaking:
                    self._speech_buffer.append(frame.copy())
                    self._silence_frames += 1

                    if self._silence_frames >= silence_frames_needed:
                        segment = self._finalize_segment(
                            trailing_silence_frames=self._silence_frames
                        )
                        if segment is not None:
                            segments.append(segment)
                            self._emit_segment(segment)
                        self._is_speaking = False
                        self._speech_buffer.clear()
                        self._silence_frames = 0
                        logger.info(
                            f"🔇 Silero speech ended at "
                            f"{self._total_frames * self.FRAME_DURATION:.2f}s"
                        )
                else:
                    if self._speech_buffer:
                        self._speech_buffer.clear()
                    self._pre_roll.append(frame.copy())
                    if len(self._pre_roll) > self.PRE_ROLL_FRAMES:
                        self._pre_roll.pop(0)
                    rms = float(np.sqrt(np.mean(frame ** 2)))
                    self._noise_floor = 0.95 * self._noise_floor + 0.05 * rms

            # Safety valve: force-finalize marathon monologues so STT stays fast
            if (
                self._is_speaking
                and max_frames_limit > 0
                and len(self._speech_buffer) >= max_frames_limit
            ):
                segment = self._finalize_segment(
                    trailing_silence_frames=self._silence_frames
                )
                if segment is not None:
                    segments.append(segment)
                    self._emit_segment(segment)
                self._is_speaking = False
                self._speech_buffer.clear()
                self._silence_frames = 0

        return segments

    def _emit_segment(self, segment: SpeechSegment) -> None:
        if self._on_segment:
            try:
                self._on_segment(segment)
            except Exception as e:
                logger.error(f"Segment callback error: {e}")

    def flush(self) -> Optional[SpeechSegment]:
        if self._is_speaking and len(self._speech_buffer) > 0:
            segment = self._finalize_segment(
                trailing_silence_frames=self._silence_frames
            )
            self._is_speaking = False
            self._speech_buffer.clear()
            self._silence_frames = 0
            return segment
        return None

    def _finalize_segment(
        self, trailing_silence_frames: int = 0
    ) -> Optional[SpeechSegment]:
        if not self._speech_buffer:
            return None

        total_frames = len(self._speech_buffer)
        active_frames = max(0, total_frames - trailing_silence_frames)
        speech_duration = active_frames * self.FRAME_DURATION

        if speech_duration < self.min_speech_duration:
            logger.debug(
                f"Silero discarding short segment ({speech_duration:.2f}s < "
                f"{self.min_speech_duration}s)"
            )
            return None

        keep_tail = int(round(self.TRAILING_SILENCE_KEEP / self.FRAME_DURATION))
        if trailing_silence_frames > keep_tail:
            trim = trailing_silence_frames - keep_tail
            frames_to_keep = self._speech_buffer[:-trim]
        else:
            frames_to_keep = self._speech_buffer

        audio = np.concatenate(frames_to_keep)
        duration = len(audio) / self.sample_rate
        end_time = self._speech_start_time + duration
        return SpeechSegment(
            audio=audio,
            start_time=self._speech_start_time,
            end_time=end_time,
            is_speech=True,
        )


def create_vad(
    engine: str = "silero",
    *,
    sample_rate: int = 16000,
    sensitivity: int = 2,
    silence_timeout: float = 0.55,
    min_speech_duration: float = 0.4,
) -> EnergyVAD | SileroVAD:
    """Create the requested VAD engine, gracefully falling back to EnergyVAD."""
    if (engine or "silero").lower() == "silero" and sample_rate == 16000:
        try:
            return SileroVAD(
                sample_rate=sample_rate,
                sensitivity=sensitivity,
                silence_timeout=silence_timeout,
                min_speech_duration=min_speech_duration,
            )
        except Exception as e:
            logger.warning(
                f"SileroVAD unavailable ({e}); falling back to EnergyVAD"
            )
    return EnergyVAD(
        sample_rate=sample_rate,
        sensitivity=sensitivity,
        silence_timeout=silence_timeout,
        min_speech_duration=min_speech_duration,
    )
