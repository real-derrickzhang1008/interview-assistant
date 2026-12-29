"""Audio capture module (system loopback and microphone).

Captures system audio output (WASAPI loopback / Stereo Mix) or a microphone,
selectable at runtime. Outputs to a thread-safe ring buffer for downstream
processing, plus an optional unbounded recording sink for full utterances.
"""

import threading
import time
import logging
from typing import Optional, Callable

import numpy as np
import sounddevice as sd

from core.audio.wasapi_loopback import (
    RenderEndpoint,
    WasapiLoopbackCapture,
    list_render_endpoints,
)

logger = logging.getLogger(__name__)


def _resample_linear(
    audio: np.ndarray, src_rate: int, dst_rate: int
) -> np.ndarray:
    """Resample mono float32 audio by linear interpolation.

    Only used as a fallback: normally we ask the device for 16 kHz directly
    (MME and WASAPI both convert for us). Some devices/host APIs refuse that
    request, so we open them at their native rate and convert here.
    """
    if src_rate == dst_rate or audio.size == 0:
        return audio

    n_out = int(round(audio.size * dst_rate / src_rate))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)

    src_idx = np.arange(audio.size, dtype=np.float64)
    dst_idx = np.linspace(0.0, audio.size - 1, n_out)
    return np.interp(dst_idx, src_idx, audio).astype(np.float32)


class AudioCapture:
    """Captures audio from a changeable device (system loopback or microphone).

    Continuously records into a ring buffer, suitable for VAD and STT
    processing. The device can be swapped at runtime via switch_device(),
    and a dedicated (unbounded) recording sink is available for cases where
    the full utterance matters, such as microphone capture.
    """

    # ── Device-name keywords used to tell real microphones apart from
    #    system-audio loopback devices ──
    # Genuine "what you hear" capture endpoints: valid candidates for
    # capturing system audio.
    LOOPBACK_KEYWORDS = (
        "stereo mix", "loopback", "wave out mix",
        "what u hear", "what you hear", "立体声混音", "混音",
    )
    # Generic mapper devices that just follow the system default
    GENERIC_KEYWORDS = (
        "声音映射器", "sound mapper", "主声音", "primary sound",
        "线路输入", "line in",
    )
    # Never microphones, but not loopback endpoints either: the Realtek
    # "PC Speaker" path is the internal beeper and opens without ever
    # delivering audio.
    NOT_A_MICROPHONE_KEYWORDS = ("pc speaker",)
    MIC_KEYWORDS = (
        "microphone", "麦克风", "マイク", "headset", "耳麦", "array",
    )

    def __init__(
        self,
        sample_rate: int = 16000,
        buffer_duration: float = 30.0,
        device_id: Optional[int] = None,
    ) -> None:
        self.sample_rate = sample_rate        # downstream rate (16 kHz)
        self.buffer_duration = buffer_duration
        self.device_id = device_id

        # Actual channel count of the loopback device (set at start())
        self._input_channels: int = 2

        # Actual stream rate of the opened device. Normally equals
        # sample_rate; if the device refuses our request we open it at its
        # native rate and resample.
        self._stream_rate: int = sample_rate

        # ── Recording sink (unbounded, unlike the ring buffer) ──
        self._recording = False
        self._recording_lock = threading.Lock()
        self._recorded_chunks: list[np.ndarray] = []

        # Ring buffer: circular buffer holding the last buffer_duration seconds
        buffer_size = int(sample_rate * buffer_duration)
        self._buffer = np.zeros(buffer_size, dtype=np.float32)
        self._buffer_lock = threading.Lock()
        self._write_pos = 0
        self._read_pos = 0            # consumer cursor for drain_new_audio()
        self._write_generation = 0    # incremented on every push / clear

        # Stream state
        self._stream: Optional[sd.InputStream] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Which backend is currently capturing: "sounddevice" (a device from
        # PortAudio, e.g. Stereo Mix or a microphone) or "wasapi_loopback".
        self._backend: Optional[str] = None
        self._loopback: Optional[WasapiLoopbackCapture] = None
        self._route: str = ""
        # Endpoint id to capture (None = follow the system default playback
        # device). Injected by the owner from the settings.
        self.output_endpoint_id: Optional[str] = None
        # True when the configured endpoint was unusable and we fell back.
        self.output_endpoint_fell_back = False
        # Counts buffers received, so a route that opens but never delivers
        # audio can be detected and rejected.
        self._buffers_seen: int = 0

        # Callbacks (level callback throttled to ~20 Hz to avoid flooding Qt)
        self._level_callback: Optional[Callable[[float], None]] = None
        self._last_level_emit: float = 0.0
        self._disconnect_callback: Optional[Callable[[str], None]] = None

    def set_level_callback(self, callback: Callable[[float], None]) -> None:
        """Set callback for real-time audio level updates (0.0 to 1.0)."""
        self._level_callback = callback

    def set_disconnect_callback(self, callback: Callable[[str], None]) -> None:
        """Set callback invoked when WASAPI loopback drops unexpectedly."""
        self._disconnect_callback = callback

    @property
    def is_running(self) -> bool:
        if self._backend == "wasapi_loopback":
            return bool(self._loopback and self._loopback.is_running)
        return self._running

    @property
    def route_description(self) -> str:
        """Human-readable description of the active capture route."""
        return self._route

    def find_loopback_device(self) -> Optional[int]:
        """Find the best device for capturing system audio output.

        Priority:
        1. Stereo Mix / "What You Hear" devices (purpose-built for this)
        2. WASAPI output device for loopback capture
        3. Default system input as last resort

        Returns the device ID, or None if not found.
        """
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()

        # ── Strategy 1: Stereo Mix / Loopback named devices ──
        for i, dev in enumerate(devices):
            if dev["max_input_channels"] <= 0:
                continue
            name = dev["name"].lower()
            if any(kw in name for kw in ["stereo mix", "loopback", "wave out mix",
                                           "what u hear", "what you hear"]):
                logger.info(
                    f"Found Stereo Mix device: [{i}] {dev['name']}"
                )
                return i

        # ── Strategy 2: WASAPI output device (loopback via WASAPI) ──
        # Find WASAPI host API
        wasapi_idx = None
        for i, api in enumerate(hostapis):
            if "wasapi" in api["name"].lower():
                wasapi_idx = i
                break

        if wasapi_idx is not None:
            # Find the default output device name to match on WASAPI
            default_out = sd.default.device[1]
            default_out_name = ""
            if default_out is not None and default_out >= 0:
                default_out_name = devices[default_out]["name"].lower()

            # Look for a WASAPI output device
            for i, dev in enumerate(devices):
                if dev["hostapi"] != wasapi_idx:
                    continue
                if dev["max_output_channels"] <= 0:
                    continue
                name = dev["name"].lower()
                # Match the default speaker device
                if "扬声器" in name or "speaker" in name:
                    logger.info(
                        f"Using WASAPI loopback: [{i}] {dev['name']} "
                        f"(output ch={dev['max_output_channels']})"
                    )
                    return i

        # ── Strategy 3: Default input device ──
        try:
            default_input = sd.default.device[0]
            if default_input is not None and default_input >= 0:
                logger.info(
                    f"Falling back to default input: [{default_input}] "
                    f"{devices[default_input]['name']}"
                )
                return default_input
        except Exception:
            pass

        logger.warning("No suitable audio capture device found")
        return None

    # ── Microphone device discovery ─────────────────────────────

    @classmethod
    def _is_loopback_like(cls, name: str) -> bool:
        """True for Stereo Mix / loopback / generic mapper devices.

        These are never valid microphones: they carry system output, so
        choosing one would silently capture the interviewer instead of the
        user's own voice.
        """
        lname = name.lower()
        return (
            any(k in lname for k in cls.LOOPBACK_KEYWORDS)
            or any(k in lname for k in cls.GENERIC_KEYWORDS)
            or any(k in lname for k in cls.NOT_A_MICROPHONE_KEYWORDS)
        )

    @classmethod
    def find_microphone_device(cls) -> Optional[int]:
        """Find the best microphone for capturing the user's own voice.

        Deliberately ignores ``sd.default.device[0]``: on many Windows
        machines that default is Stereo Mix, not a microphone.

        Priority: WASAPI device whose name looks like a mic > any mic-looking
        device > any non-loopback WASAPI input > any other non-loopback input.
        """
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()

        wasapi_idx = None
        for i, api in enumerate(hostapis):
            if "wasapi" in api["name"].lower():
                wasapi_idx = i
                break

        candidates: list[tuple[int, int, str]] = []
        for i, dev in enumerate(devices):
            if dev["max_input_channels"] <= 0:
                continue
            name = dev["name"]
            if cls._is_loopback_like(name):
                continue
            lname = name.lower()
            is_wasapi = wasapi_idx is not None and dev["hostapi"] == wasapi_idx
            looks_like_mic = any(k in lname for k in cls.MIC_KEYWORDS)
            if is_wasapi and looks_like_mic:
                priority = 0
            elif looks_like_mic:
                priority = 1
            elif is_wasapi:
                priority = 2
            else:
                priority = 3
            candidates.append((priority, i, name))

        if not candidates:
            logger.warning("No microphone device found")
            return None

        candidates.sort(key=lambda item: (item[0], item[1]))
        best_id = candidates[0][1]
        logger.info(f"Auto-selected microphone: [{best_id}] {candidates[0][2]}")
        return best_id

    @staticmethod
    def _host_rank(hostapi_name: str) -> int:
        """Prefer WASAPI, then MME, then anything else.

        Host API names are e.g. "Windows WASAPI" / "MME" / "Windows WDM-KS",
        so this must match on substrings rather than equality.
        """
        lowered = hostapi_name.lower()
        if "wasapi" in lowered:
            return 0
        if "mme" in lowered:
            return 1
        return 2

    @staticmethod
    def _normalize_device_name(name: str) -> str:
        """Normalize a PortAudio device name for cross-host-API deduplication.

        Unlike splitting at '(' (which wrongly collapsed 'Microphone (Realtek)'
        and 'Microphone (USB Mic)' into the same key), this keeps the hardware
        qualifier inside parentheses while removing whitespace noise and empty
        WDM-KS suffixes like ' 1 ()'.
        """
        cleaned = " ".join(name.strip().lower().split())
        if cleaned.endswith("()"):
            cleaned = cleaned[:-2].strip().rstrip("0123456789 -_")
        return cleaned or name.strip().lower()

    @classmethod
    def _is_same_physical_device(cls, name_a: str, name_b: str) -> bool:
        """True when two PortAudio names refer to the same physical mic.

        PortAudio MME truncates names to 31 characters (e.g.
        'Microphone Array (Intel® Smart' vs full WASAPI name), and WDM-KS
        sometimes appends ' 1 ()' without the parenthetical hardware name.
        """
        a = cls._normalize_device_name(name_a)
        b = cls._normalize_device_name(name_b)
        if a == b:
            return True
        # MME 31-char truncation: shorter name is a prefix of the longer name
        # (require enough characters AND either '(' already opened or long match
        # so 'Microphone' never matches 'Microphone (USB)' unless no paren exists)
        short, long = (a, b) if len(a) <= len(b) else (b, a)
        if len(short) >= 16 and long.startswith(short):
            return True
        # WDM-KS variant without parenthetical detail, e.g. 'microphone array'
        # vs 'microphone array (intel...)' when one had '()' stripped.
        a_has_paren = "(" in name_a and not name_a.strip().endswith("()")
        b_has_paren = "(" in name_b and not name_b.strip().endswith("()")
        if a_has_paren != b_has_paren:
            bare = a if not a_has_paren else b
            full = b if not a_has_paren else a
            full_base = full.split("(")[0].strip().rstrip("0123456789 -_")
            if bare and bare == full_base:
                return True
        return False

    @classmethod
    def list_input_devices(cls, include_loopback: bool = False) -> list[dict]:
        """List input-capable devices for UI selection.

        One entry per physical device: host-API duplicates are collapsed,
        keeping the WASAPI entry when there is one, then MME. Distinct physical
        microphones (e.g. Realtek vs USB vs Bluetooth) are all preserved.
        """
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()

        candidates: list[tuple[int, int, dict]] = []
        for i, dev in enumerate(devices):
            if dev["max_input_channels"] <= 0:
                continue
            name = dev["name"]
            if not include_loopback and cls._is_loopback_like(name):
                continue

            hostapi_name = hostapis[dev["hostapi"]]["name"]
            item = {
                "id": i,
                "name": name,
                "hostapi": hostapi_name,
                "inputs": dev["max_input_channels"],
                "sample_rate": dev["default_samplerate"],
            }
            candidates.append((cls._host_rank(hostapi_name), i, item))

        # Process best host APIs (WASAPI, then MME) first so untruncated WASAPI
        # entries always win over truncated MME/DirectSound/WDM-KS clones.
        candidates.sort(key=lambda e: (e[0], e[1]))
        deduped: list[dict] = []
        for _, _, item in candidates:
            if any(
                cls._is_same_physical_device(item["name"], existing["name"])
                for existing in deduped
            ):
                continue
            deduped.append(item)

        return deduped

    @classmethod
    def resolve_microphone_device(
        cls, device_id: Optional[int], device_name: str = ""
    ) -> Optional[int]:
        """Resolve a configured microphone safely across PortAudio index shifts.

        If the stored integer index still points to a matching non-loopback
        input device, use it. Otherwise try finding the device by its stored
        name (handling USB plug/unplug index shifts), and finally auto-detect.
        """
        devices = sd.query_devices()

        def _valid_mic(idx: int) -> bool:
            if idx < 0 or idx >= len(devices):
                return False
            dev = devices[idx]
            return (
                dev["max_input_channels"] > 0
                and not cls._is_loopback_like(dev["name"])
            )

        if device_id is not None:
            if _valid_mic(device_id):
                actual_name = devices[device_id]["name"]
                if not device_name or cls._is_same_physical_device(actual_name, device_name):
                    return device_id
                logger.warning(
                    f"Configured mic index [{device_id}] now points to "
                    f"'{actual_name}' instead of '{device_name}'; searching by name"
                )

        if device_name:
            for item in cls.list_input_devices():
                if cls._is_same_physical_device(item["name"], device_name):
                    logger.info(
                        f"Resolved microphone '{device_name}' to new index [{item['id']}]"
                    )
                    return item["id"]

        if device_id is not None and _valid_mic(device_id):
            return device_id

        return cls.find_microphone_device()

    @staticmethod
    def get_device_name(device_id: Optional[int]) -> str:
        """Human-readable name for a device id (for logs/UI)."""
        if device_id is None:
            return "system default"
        try:
            return str(sd.query_devices(device_id)["name"])
        except Exception:
            return f"device {device_id}"

    def start(
        self,
        device_id: Optional[int] = None,
        explicit_device: bool = False,
    ) -> None:
        """Start capture from a PortAudio device (microphone or Stereo Mix).

        System audio normally goes through :meth:`start_system_audio`, which
        prefers WASAPI loopback and uses this method as its fallback.

        Args:
            device_id: Device to open. None keeps the previously resolved one.
            explicit_device: Accepted for compatibility; a different device is
                never substituted here. On many Windows machines the system
                default *input* is Stereo Mix, so an unverified fallback would
                silently capture the wrong source — picking a different device
                is :meth:`start_system_audio`'s job.
        """
        if self.is_running:
            return

        if device_id is not None:
            self.device_id = device_id

        # Find device
        if self.device_id is None:
            self.device_id = self.find_loopback_device()
        if self.device_id is None:
            raise RuntimeError("No audio capture device found")

        # Query the device info
        dev_info = sd.query_devices(self.device_id)
        hostapi_name = sd.query_hostapis(dev_info["hostapi"])["name"]
        device_channels = dev_info["max_input_channels"]
        if device_channels <= 0:
            # Pure output device (WASAPI loopback):
            # output channels become loopback input channels
            device_channels = dev_info["max_output_channels"]
        if device_channels <= 0:
            device_channels = 2

        is_wasapi = "wasapi" in hostapi_name.lower()
        native_rate = int(dev_info["default_samplerate"] or self.sample_rate)

        logger.info(
            f"Opening [{self.device_id}] \"{dev_info['name']}\" "
            f"hostapi={hostapi_name}, channels={device_channels}, "
            f"sr={self.sample_rate}"
        )
        self._input_channels = device_channels

        # ── Attempt matrix: same device, progressively less demanding ──
        # 1. requested rate + WASAPI auto-convert (best case)
        # 2. requested rate, no extra settings
        # 3. the device's own native rate (caller resamples)
        attempts: list[tuple[int, bool]] = [
            (self.sample_rate, is_wasapi),
            (self.sample_rate, False),
        ]
        if native_rate != self.sample_rate:
            attempts.append((native_rate, False))

        last_error = None
        for index, (rate, use_wasapi) in enumerate(attempts, start=1):
            extra_settings = None
            if use_wasapi:
                try:
                    extra_settings = sd.WasapiSettings(auto_convert=True)
                except Exception:
                    extra_settings = None  # WasapiSettings is optional

            try:
                self._stream = sd.InputStream(
                    device=self.device_id,
                    channels=device_channels,
                    samplerate=rate,
                    dtype=np.float32,
                    callback=self._audio_callback,
                    extra_settings=extra_settings,
                )
                self._stream.start()
                self._running = True
                self._stream_rate = int(rate)
                self._backend = "sounddevice"
                self._route = (
                    f"设备 [{self.device_id}] {dev_info['name']} "
                    f"({hostapi_name}, {self._stream_rate} Hz)"
                )
                if self._stream_rate != self.sample_rate:
                    logger.warning(
                        f"Device runs at {self._stream_rate} Hz; resampling "
                        f"to {self.sample_rate} Hz"
                    )
                logger.info(
                    f"Audio capture started: device={self.device_id}, "
                    f"channels={device_channels}, stream_sr={self._stream_rate}, "
                    f"out_sr={self.sample_rate}"
                )
                return
            except Exception as e:
                last_error = e
                logger.warning(
                    f"Audio open attempt {index}/{len(attempts)} failed: {e}"
                )

        # All attempts failed
        raise RuntimeError(
            f"Failed to open device [{self.device_id}] "
            f"({dev_info['name']}) after {len(attempts)} attempts. "
            f"Last error: {last_error}"
        )

    # ── System audio: WASAPI loopback first, device fallback second ──

    def start_loopback(self, device_id: Optional[str] = None) -> None:
        """Capture system audio through WASAPI loopback.

        Microsoft's supported way to record system output. Unlike Stereo Mix
        it needs no extra endpoint and keeps working while conferencing
        software holds the audio device.

        Args:
            device_id: Endpoint to capture. ``None`` follows the current
                system default playback device.
        """
        if self.is_running:
            return

        loopback = WasapiLoopbackCapture(
            on_audio=self._push_audio,
            target_sample_rate=self.sample_rate,
            device_id=device_id,
            on_disconnect=self._on_loopback_disconnect,
        )
        try:
            loopback.start()
        except Exception:
            loopback.stop()
            raise

        self._loopback = loopback
        self._stream_rate = loopback.output_rate or loopback.mix_rate or self.sample_rate
        self._backend = "wasapi_loopback"
        self._route = (
            f"WASAPI 回环 ({loopback.device_name}, {self._stream_rate} Hz)"
        )
        logger.info(f"System audio route: {self._route}")

    def _on_loopback_disconnect(self, reason: str) -> None:
        """Forward unexpected loopback loss to the owner (e.g. device unplug)."""
        cb = self._disconnect_callback
        if cb is not None:
            try:
                cb(reason)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"AudioCapture disconnect callback error: {exc}")

    @staticmethod
    def list_render_endpoints() -> list[RenderEndpoint]:
        """Playback devices available for loopback capture (may be empty)."""
        try:
            return list_render_endpoints()
        except Exception as exc:  # noqa: BLE001 - never break the UI
            logger.warning(f"Could not list render endpoints: {exc}")
            return []

    @classmethod
    def find_loopback_candidates(cls) -> list[int]:
        """Stereo Mix style devices, best host API first.

        Used only as the fallback route: these endpoints are frequently
        unopenable while a conferencing app is running.
        """
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()

        ranked: list[tuple[int, int]] = []
        for i, dev in enumerate(devices):
            if dev["max_input_channels"] <= 0:
                continue
            lname = dev["name"].lower()
            if not any(k in lname for k in cls.LOOPBACK_KEYWORDS):
                continue
            hostapi_name = hostapis[dev["hostapi"]]["name"]
            ranked.append((cls._host_rank(hostapi_name), i))

        ranked.sort()
        return [i for _, i in ranked]

    def _delivers_audio(self, timeout: float = 0.9) -> bool:
        """True when the active device-backed capture hands us buffers.

        Some capture endpoints (notably WDM-KS "PC Speaker" entries) open
        successfully but never deliver a single buffer, which would leave the
        user staring at a dead level meter — so the fallback chain verifies
        liveness. A device-backed stream always delivers buffers, even while
        the machine is silent.

        This must NOT be applied to WASAPI loopback: loopback delivers nothing
        at all while the render endpoint is idle (nobody playing anything),
        which is the normal state when the user clicks "开始监听" before the
        interviewer starts talking. Requiring buffers there would reject the
        good route and fall back to Stereo Mix.
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._buffers_seen > 0:
                return True
            time.sleep(0.02)
        return self._buffers_seen > 0

    def start_system_audio(self) -> str:
        """Start capturing system audio, preferring the most robust route.

        Order:
          1. the configured playback endpoint (if one is pinned),
          2. the system default playback endpoint,
          3. Stereo Mix style capture devices,
        and an error naming every failed route when none of them works.

        Returns a description of the route that was used. Raises RuntimeError
        when nothing works.
        """
        if self.is_running:
            return self._route

        errors: list[str] = []
        self._buffers_seen = 0
        self.output_endpoint_fell_back = False

        # 1. A specifically chosen endpoint, if it is still available.
        #    Opening successfully is enough: a silent endpoint is not a fault
        #    (loopback delivers nothing while nobody is playing anything,
        #    which is exactly the state when the user clicks 开始监听).
        if self.output_endpoint_id:
            try:
                self.start_loopback(self.output_endpoint_id)
                return self._route
            except Exception as e:
                errors.append(f"指定设备: {e}")
                logger.warning(
                    f"Configured playback device is unavailable, falling back "
                    f"to the system default: {e}"
                )
                self.stop()
                self.output_endpoint_fell_back = True

        # 2. The system default playback endpoint.
        try:
            self.start_loopback(None)
            return self._route
        except Exception as e:
            errors.append(f"WASAPI 回环: {e}")
            logger.warning(f"WASAPI loopback unavailable: {e}")
            self.stop()

        # 3. Stereo Mix / loopback-style capture endpoints, tried in order.
        #    These must prove they actually deliver audio before being used.
        candidates = self.find_loopback_candidates()
        if not candidates:
            errors.append("没有找到 Stereo Mix 类的采集设备")
        for dev_id in candidates:
            try:
                self._buffers_seen = 0
                self.start(dev_id)
                if self._delivers_audio():
                    logger.info(f"System audio route: {self._route}")
                    return self._route
                errors.append(
                    f"设备 [{dev_id}] {self.get_device_name(dev_id)}: 已打开但无音频数据"
                )
                logger.warning(f"Device [{dev_id}] opened but delivered no audio")
                self.stop()
            except Exception as e:
                errors.append(f"设备 [{dev_id}] {self.get_device_name(dev_id)}: {e}")
                logger.warning(f"Loopback device [{dev_id}] unusable: {e}")
                self.stop()

        raise RuntimeError("；".join(errors))

    def stop(self) -> None:
        """Stop capture on whichever backend is active."""
        if self._loopback is not None:
            try:
                self._loopback.stop()
            except Exception as e:
                logger.warning(f"Error stopping WASAPI loopback: {e}")
            self._loopback = None

        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as e:
                logger.warning(f"Error closing stream: {e}")
            self._stream = None

        self._backend = None
        logger.info("Audio capture stopped")

    def switch_device(self, device_id: int) -> None:
        """Stop capture, move to ``device_id`` and restart capturing there.

        Buffered audio is discarded so samples from the previous device cannot
        leak into the new one (e.g. system audio appearing in a microphone
        transcription).
        """
        self.stop()
        self.clear_buffer()
        self.device_id = device_id
        self.start(device_id, explicit_device=True)

    def clear_buffer(self) -> None:
        """Discard everything currently in the ring buffer."""
        with self._buffer_lock:
            self._buffer.fill(0.0)
            self._write_pos = 0
            self._read_pos = 0
            self._write_generation += 1

    @property
    def write_cursor_state(self) -> tuple[int, int]:
        """Snapshot of ``(write_generation, write_pos)`` for staleness checks.

        Because direct tests may update ``_write_pos`` without calling
        ``_push_audio``, including ``_write_pos`` ensures both paths advance
        the state whenever new samples enter the ring buffer.
        """
        with self._buffer_lock:
            return (self._write_generation, self._write_pos)

    def drain_new_audio(self) -> np.ndarray:
        """Return only the samples written since the previous drain call.

        Tracks ``_read_pos`` modulo the ring buffer length so consecutive
        polls never overlap or repeat samples (and idle loopback periods
        cleanly return an empty array).
        """
        with self._buffer_lock:
            buf_len = len(self._buffer)
            if self._read_pos == self._write_pos:
                return np.zeros(0, dtype=np.float32)
            if self._write_pos > self._read_pos:
                chunk = self._buffer[self._read_pos:self._write_pos].copy()
            else:
                chunk = np.concatenate([
                    self._buffer[self._read_pos:],
                    self._buffer[:self._write_pos],
                ])
            self._read_pos = self._write_pos
            return chunk

    # ── Recording sink (unbounded, for full-utterance capture) ──

    def begin_recording(self) -> None:
        """Start accumulating audio into a dedicated buffer.

        Unlike the ring buffer this is not limited by ``buffer_duration``, so
        a long microphone utterance is captured in full.
        """
        with self._recording_lock:
            self._recorded_chunks = []
            self._recording = True
        logger.debug("Recording sink started")

    def end_recording(self) -> np.ndarray:
        """Stop accumulating and return everything captured since begin_recording()."""
        with self._recording_lock:
            self._recording = False
            chunks = self._recorded_chunks
            self._recorded_chunks = []
        logger.debug(f"Recording sink stopped ({len(chunks)} chunks)")

        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks)

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def recorded_duration(self) -> float:
        """Duration in seconds of the audio captured so far by the sink."""
        with self._recording_lock:
            total = sum(len(chunk) for chunk in self._recorded_chunks)
        return total / self.sample_rate

    def _audio_callback(
        self, indata: np.ndarray, frames: int, time, status
    ) -> None:
        """Sounddevice stream callback - runs in audio thread."""
        if status:
            logger.debug(f"Audio callback status: {status}")

        # Mix to mono: average all channels
        if indata.ndim > 1 and indata.shape[1] > 1:
            data = indata.mean(axis=1).copy()
        else:
            data = indata.flatten().copy()

        self._push_audio(data)

    def _push_audio(self, data: np.ndarray) -> None:
        """Feed mono float32 audio (at the stream rate) into the pipeline.

        Shared by both backends: the sounddevice callback and the WASAPI
        loopback reader. Handles resampling, the UI level meter, the recording
        sink and the ring buffer.
        """
        if data is None or len(data) == 0:
            return

        self._buffers_seen += 1

        # Fallback path: the device runs at a different rate than we need
        if self._stream_rate != self.sample_rate:
            data = _resample_linear(data, self._stream_rate, self.sample_rate)

        # Calculate level for UI (throttled to ~20 Hz to avoid flooding Qt)
        if self._level_callback and len(data) > 0:
            now = time.monotonic()
            if now - self._last_level_emit >= 0.05:
                self._last_level_emit = now
                level = float(np.sqrt(np.mean(data ** 2)) * 10)  # scale RMS
                level = min(level, 1.0)
                self._level_callback(level)

        # Feed the recording sink (check _recording inside lock to prevent
        # a chunk leaking into the next recording after end_recording()).
        if self._recording:
            with self._recording_lock:
                if self._recording:
                    self._recorded_chunks.append(data.copy())

        # Write to ring buffer
        with self._buffer_lock:
            n = len(data)
            buf_len = len(self._buffer)
            self._write_generation += 1
            if n >= buf_len:
                # A single chunk larger than the buffer: keep the tail
                self._buffer[:] = data[-buf_len:]
                self._write_pos = 0
                self._read_pos = 1 if buf_len > 1 else 0
                return
            old_write = self._write_pos
            unread_before = (old_write - self._read_pos) % buf_len
            if old_write + n <= buf_len:
                self._buffer[old_write:old_write + n] = data
            else:
                # Wrap around
                first_part = buf_len - old_write
                self._buffer[old_write:] = data[:first_part]
                self._buffer[:n - first_part] = data[first_part:]
            self._write_pos = (old_write + n) % buf_len
            # If the writer lapped the reader, advance _read_pos to oldest valid
            if unread_before + n >= buf_len:
                self._read_pos = (self._write_pos + 1) % buf_len

    def get_recent_audio(self, duration: float) -> np.ndarray:
        """Get the most recent `duration` seconds of audio from the ring buffer.

        Args:
            duration: Number of seconds to retrieve (capped at buffer_duration).

        Returns:
            numpy array of float32 audio samples.
        """
        duration = min(duration, self.buffer_duration)
        n_samples = int(self.sample_rate * duration)

        with self._buffer_lock:
            if self._write_pos >= n_samples:
                return self._buffer[self._write_pos - n_samples:self._write_pos].copy()
            else:
                # Wrapped around
                first_part = n_samples - self._write_pos
                return np.concatenate([
                    self._buffer[-first_part:],
                    self._buffer[:self._write_pos],
                ])

    def get_all_buffered(self) -> np.ndarray:
        """Get all audio currently in the ring buffer."""
        return self.get_recent_audio(self.buffer_duration)

    def get_sample_rate(self) -> int:
        return self.sample_rate

    @staticmethod
    def list_devices() -> list[dict]:
        """List all available audio devices for debugging."""
        devices = []
        for i, dev in enumerate(sd.query_devices()):
            devices.append({
                "id": i,
                "name": dev["name"],
                "inputs": dev["max_input_channels"],
                "outputs": dev["max_output_channels"],
                "sample_rate": dev["default_samplerate"],
                "hostapi": dev["hostapi"],
            })
        return devices
