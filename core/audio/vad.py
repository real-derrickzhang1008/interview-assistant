"""Voice Activity Detection (VAD) using energy-based thresholding.

Pure Python implementation - no C extensions required.
Uses RMS energy with adaptive noise floor tracking to detect
speech segments in an audio stream.
"""

import logging
from dataclasses import dataclass
from typing import Optional, Callable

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
    #: Trimming the remaining silence_timeout tail speeds up Whisper and avoids
    #: end-of-audio hallucinations.
    TRAILING_SILENCE_KEEP = 0.24

    def __init__(
        self,
        sample_rate: int = 16000,
        sensitivity: int = 2,       # 0=most sensitive, 3=least
        silence_timeout: float = 1.5,  # seconds of silence to end segment
        min_speech_duration: float = 0.5,  # minimum segment in seconds
        speech_start_frames: int = 5,  # consecutive frames to confirm start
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
        self._pre_roll: list[np.ndarray] = []  # up to 2 silence frames before speech
        self._remainder: np.ndarray = np.zeros(0, dtype=np.float32)
        self._speech_start_time: float = 0.0
        self._silence_frames: int = 0
        self._speech_frames: int = 0    # Confirm speech start
        self._total_frames: int = 0

        # Callback
        self._on_segment: Optional[Callable[[SpeechSegment], None]] = None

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
        """Current speech-detection threshold in RMS terms.

        Uses the same floor guard as the detector itself, so this is the value
        actually being applied (and is safe to display/log).
        """
        return max(self._noise_floor, self.MIN_NOISE_FLOOR) * self._threshold_mult

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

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
        self._remainder = audio[consumed:].copy() if consumed < len(audio) else np.zeros(0, dtype=np.float32)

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
            # Use a minimum floor so we don't go to zero
            effective_floor = max(self._noise_floor, self.MIN_NOISE_FLOOR)
            threshold = effective_floor * self._threshold_mult

            if rms > threshold:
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
                    # so they cannot accumulate and corrupt the next utterance.
                    if self._speech_buffer:
                        self._speech_buffer.clear()
                    self._pre_roll.append(frame.copy())
                    if len(self._pre_roll) > 2:
                        self._pre_roll.pop(0)

                # Update noise floor only during silence
                self._noise_floor = (
                    self._noise_alpha * self._noise_floor
                    + (1 - self._noise_alpha) * rms
                )

        return segments

    def flush(self) -> Optional[SpeechSegment]:
        """Force-flush any in-progress speech segment.

        Call this when stopping capture to get the last segment.
        """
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
        """Build a SpeechSegment from the current speech buffer.

        Measures speech duration *excluding* trailing silence so
        ``min_speech_duration`` genuinely rejects brief clicks/noise bursts,
        and trims excess trailing silence before handing audio to STT.
        """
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
