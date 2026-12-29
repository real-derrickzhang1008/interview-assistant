"""WASAPI loopback capture implemented with the standard library only.

Stereo Mix ("what you hear") is a driver-provided capture endpoint that many
vendors ship disabled, and that conferencing software (Zoom/Teams) commonly
makes unopenable for the whole duration of a call — every host API then fails
with errors such as ``MME error 1``, ``PaErrorCode -9996`` or
``WdmSyncIoctl``. Measured on this machine with Zoom running: MME, DirectSound,
WASAPI and WDM-KS Stereo Mix variants all refused to open.

WASAPI loopback taps the *render* endpoint directly through the Windows Core
Audio API. It is the Microsoft-sanctioned way to capture system output, needs
no extra hardware endpoint, and coexists with any other application holding
the device.

Implemented with ``ctypes`` only (no third-party dependency), which matters on
Python versions where compiled audio packages have no wheels yet.
"""

import ctypes
import logging
import threading
import time
from ctypes import POINTER, byref, c_void_p
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── COM / Core Audio constants ───────────────────────────────────
CLSCTX_ALL = 0x17
COINIT_MULTITHREADED = 0x0
RPC_E_CHANGED_MODE = -2147417850  # 0x80010106

eRender = 0     # EDataFlow
eConsole = 0    # ERole
DEVICE_STATE_ACTIVE = 0x00000001

AUDCLNT_SHAREMODE_SHARED = 0
AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY = 0x08000000
AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM = 0x80000000
AUDCLNT_BUFFERFLAGS_SILENT = 0x2

WAVE_FORMAT_PCM = 0x0001
WAVE_FORMAT_IEEE_FLOAT = 0x0003
WAVE_FORMAT_EXTENSIBLE = 0xFFFE

#: 100 ms in 100-nanosecond units (large enough that Windows' 15.6 ms timer
#: granularity never causes packet drops while polling every 10 ms).
BUFFER_DURATION_100NS = 1_000_000


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        d4 = "".join(f"{b:02X}" for b in self.Data4)
        return (f"{{{self.Data1:08X}-{self.Data2:04X}-{self.Data3:04X}-"
                f"{d4[:4]}-{d4[4:]}}}")


def _guid(text: str) -> GUID:
    """Parse a GUID from its canonical string form."""
    d1, d2, d3, d4, d5 = text.strip().strip("{}").split("-")
    tail = bytes.fromhex(d4 + d5)
    return GUID(int(d1, 16), int(d2, 16), int(d3, 16), (ctypes.c_ubyte * 8)(*tail))


CLSID_MMDeviceEnumerator = _guid("BCDE0395-E52F-467C-8E3D-C4579291692E")
IID_IMMDeviceEnumerator = _guid("A95664D2-9614-4F35-A746-DE8DB63617E6")
IID_IAudioClient = _guid("1CB9AD4C-DBFA-4C32-B178-C2F568A703B2")
IID_IAudioCaptureClient = _guid("C8ADBD64-E71E-48A0-A4DE-185C395CD317")
IID_IPropertyStore = _guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99")

PKEY_Device_FriendlyName = _guid("A45C254E-DF1C-4EFD-8020-67D146A850E0")
PKEY_DEVICE_FRIENDLY_NAME_PID = 14


class WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", ctypes.c_ushort),
        ("nChannels", ctypes.c_ushort),
        ("nSamplesPerSec", ctypes.c_uint32),
        ("nAvgBytesPerSec", ctypes.c_uint32),
        ("nBlockAlign", ctypes.c_ushort),
        ("wBitsPerSample", ctypes.c_ushort),
        ("cbSize", ctypes.c_ushort),
    ]


class WAVEFORMATEXTENSIBLE(ctypes.Structure):
    """Byte-exact WAVEFORMATEXTENSIBLE.

    Declared flat on purpose: ctypes rounds ``sizeof(WAVEFORMATEX)`` up to 20
    while the C struct is 18 bytes, so nesting it would shift every following
    field (``SubFormat`` would land at offset 28 instead of 24) and format
    detection would read garbage. Offsets here: 0,2,4,8,12,14,16,18,20,24.
    """

    _fields_ = [
        ("wFormatTag", ctypes.c_ushort),
        ("nChannels", ctypes.c_ushort),
        ("nSamplesPerSec", ctypes.c_uint32),
        ("nAvgBytesPerSec", ctypes.c_uint32),
        ("nBlockAlign", ctypes.c_ushort),
        ("wBitsPerSample", ctypes.c_ushort),
        ("cbSize", ctypes.c_ushort),
        ("wValidBitsPerSample", ctypes.c_ushort),
        ("dwChannelMask", ctypes.c_uint32),
        ("SubFormat", GUID),
    ]


class _PROPERTYKEY(ctypes.Structure):
    _fields_ = [("fmtid", GUID), ("pid", ctypes.c_uint32)]


class _PROPVARIANT(ctypes.Structure):
    """Minimal PROPVARIANT padded to the full 24-byte x64 struct size.

    On 64-bit Windows sizeof(PROPVARIANT) is 24 bytes (8-byte header + 16-byte
    union). PropVariantClear zeroes all 24 bytes, so omitting the trailing
    8-byte pad causes an 8-byte heap buffer overflow on every call.
    """

    _fields_ = [
        ("vt", ctypes.c_ushort),
        ("wReserved1", ctypes.c_ushort),
        ("wReserved2", ctypes.c_ushort),
        ("wReserved3", ctypes.c_ushort),
        ("pointer_value", c_void_p),
        ("_pad", ctypes.c_uint64),
    ]


# Dedicated ole32 handle with explicit argtypes so 64-bit pointers are never
# truncated and we don't mutate the shared ctypes.windll.ole32 prototypes.
_ole32 = ctypes.WinDLL("ole32")
_ole32.CoTaskMemFree.argtypes = [c_void_p]
_ole32.CoTaskMemFree.restype = None
_ole32.PropVariantClear.argtypes = [POINTER(_PROPVARIANT)]
_ole32.PropVariantClear.restype = ctypes.c_long


def _com_method(interface_ptr, index: int, restype, *argtypes):
    """Return a callable for COM vtable slot ``index`` of ``interface_ptr``."""
    vtable = ctypes.cast(interface_ptr, POINTER(POINTER(c_void_p)))[0]
    prototype = ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)
    return prototype(vtable[index])


def _hr(hr: int) -> str:
    return f"0x{hr & 0xFFFFFFFF:08X}"


def _release(interface_ptr) -> None:
    """IUnknown::Release — vtable slot 2."""
    if interface_ptr:
        try:
            _com_method(interface_ptr, 2, ctypes.c_long)(interface_ptr)
        except Exception:  # pragma: no cover - best-effort cleanup
            pass


class WasapiError(RuntimeError):
    """Raised when Windows cannot provide loopback capture."""


@dataclass(frozen=True)
class RenderEndpoint:
    """A playback endpoint that can be captured through WASAPI loopback.

    ``endpoint_id`` is the system-generated endpoint identifier
    (``{0.0.0.00000000}.{guid}``). It is stable across restarts and device
    rescanning, which is why it — not a PortAudio device index — is what gets
    persisted in the settings: PortAudio indices shift whenever any device is
    added or removed, and the same physical device appears under a different
    index (and an often truncated name) for every host API.
    """

    endpoint_id: str
    name: str
    is_default: bool = False

    def label(self) -> str:
        """Display label used in the device menus."""
        return f"{self.name}　★系统默认" if self.is_default else self.name


class WasapiLoopbackCapture:
    """Captures system audio output via WASAPI loopback.

    Audio is delivered to ``on_audio`` as mono float32. When
    ``target_sample_rate`` is given, the capture is opened with
    ``AUTOCONVERTPCM`` so Windows performs a high-quality sample-rate
    conversion itself (naive decimation would alias energy above the Nyquist
    frequency back into the speech band and hurt recognition).
    """

    #: Poll interval used while the endpoint has no data queued.
    POLL_INTERVAL = 0.01

    def __init__(
        self,
        on_audio: Callable[[np.ndarray], None],
        target_sample_rate: Optional[int] = 16000,
        device_id: Optional[str] = None,
        on_disconnect: Optional[Callable[[str], None]] = None,
    ) -> None:
        """
        Args:
            on_audio: Receives mono float32 chunks.
            target_sample_rate: Rate to ask Windows to convert to.
            device_id: Endpoint id to capture. ``None`` follows the current
                default render endpoint (which is also what makes the app
                follow the user when they switch output devices).
            on_disconnect: Optional callback invoked when the stream terminates
                unexpectedly (e.g. AUDCLNT_E_DEVICE_INVALIDATED on unplug).
        """
        self._on_audio = on_audio
        self._on_disconnect = on_disconnect
        self._target_rate = target_sample_rate
        self._device_id = device_id
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._ready = threading.Event()
        self._error: Optional[Exception] = None
        self._running = False
        self._disconnect_reason: str = ""

        #: Sample rate of the audio handed to ``on_audio``.
        self.output_rate: int = 0
        #: Sample rate of the endpoint's own mix format.
        self.mix_rate: int = 0
        #: Number of channels in the endpoint's mix format.
        self.mix_channels: int = 0
        self.device_name: str = ""
        #: Endpoint id actually captured (empty until the stream is opened).
        self.endpoint_id: str = ""
        #: Human-readable description of the negotiated format.
        self.format_desc: str = ""
        self.frames_captured: int = 0

    # ── Public API ───────────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def last_error(self) -> Optional[Exception]:
        return self._error

    def start(self, timeout: float = 8.0) -> None:
        """Open the loopback stream and begin capturing.

        Raises WasapiError when the stream cannot be opened.
        """
        if self._running:
            return

        self._stop_event.clear()
        self._ready.clear()
        self._error = None
        self._disconnect_reason = ""

        self._thread = threading.Thread(
            target=self._run, name="wasapi-loopback", daemon=True
        )
        self._thread.start()

        if not self._ready.wait(timeout):
            self._stop_event.set()
            self._thread.join(timeout=2.0)
            raise WasapiError("Timed out opening the WASAPI loopback stream")

        if self._error is not None:
            raise WasapiError(str(self._error)) from self._error

        self._running = True
        mix_info = (
            f" (endpoint mix {self.mix_channels}ch @ {self.mix_rate} Hz)"
            if self.mix_rate
            else ""
        )
        logger.info(
            f"WASAPI loopback on \"{self.device_name}\": {self.format_desc}{mix_info}"
        )

    def stop(self) -> None:
        """Stop capturing and release the endpoint."""
        if self._thread is None:
            self._running = False
            return
        self._stop_event.set()
        self._thread.join(timeout=3.0)
        self._thread = None
        self._running = False
        logger.info("WASAPI loopback stopped")

    # ── Worker ───────────────────────────────────────────────────

    def _run(self) -> None:
        audio_client = None
        capture_client = None
        device = None
        enumerator = None
        com_initialised = False

        try:
            hr = ctypes.windll.ole32.CoInitializeEx(None, COINIT_MULTITHREADED)
            if hr in (0, 1):
                com_initialised = True
            elif hr != RPC_E_CHANGED_MODE:
                raise WasapiError(f"CoInitializeEx failed: {_hr(hr)}")

            enumerator = c_void_p()
            hr = ctypes.windll.ole32.CoCreateInstance(
                byref(CLSID_MMDeviceEnumerator), None, CLSCTX_ALL,
                byref(IID_IMMDeviceEnumerator), byref(enumerator),
            )
            if hr < 0:
                raise WasapiError(f"CoCreateInstance(MMDeviceEnumerator): {_hr(hr)}")

            device = self._resolve_device(enumerator)

            self.device_name = _device_friendly_name(device) or "render endpoint"
            self.endpoint_id = _device_id(device)

            audio_client, capture_client, sample_kind = self._open_stream(device)
            if audio_client is None:
                raise WasapiError(
                    "No usable loopback format (tried 16 kHz autoconvert and "
                    "the endpoint mix format)"
                )

            # IAudioClient::Start (slot 10)
            hr = _com_method(audio_client, 10, ctypes.c_long)(audio_client)
            if hr < 0:
                raise WasapiError(f"IAudioClient::Start: {_hr(hr)}")

            self._ready.set()
            self._capture_loop(capture_client, sample_kind)

        except Exception as exc:  # noqa: BLE001 - surfaced through start()
            self._error = exc
            self._ready.set()
            logger.error(f"WASAPI loopback failed: {exc}")
        finally:
            try:
                if audio_client:
                    _com_method(audio_client, 11, ctypes.c_long)(audio_client)  # Stop
            except Exception:
                pass
            _release(capture_client)
            _release(audio_client)
            _release(device)
            _release(enumerator)
            if com_initialised:
                try:
                    ctypes.windll.ole32.CoUninitialize()
                except Exception:
                    pass
            self._running = False
            if self._disconnect_reason and not self._stop_event.is_set():
                cb = self._on_disconnect
                if cb is not None:
                    try:
                        cb(self._disconnect_reason)
                    except Exception as cb_exc:  # noqa: BLE001
                        logger.warning(f"Disconnect callback error: {cb_exc}")

    def _resolve_device(self, enumerator):
        """Return the IMMDevice to capture: the configured one, or the default.

        Raises WasapiError when a specifically requested endpoint can no longer
        be opened (unplugged, disabled, renamed), so that the caller can fall
        back to the default endpoint with a clear message instead of failing.
        """
        if self._device_id:
            device = c_void_p()
            # IMMDeviceEnumerator::GetDevice (slot 5) takes the id *string*
            hr = _com_method(enumerator, 5, ctypes.c_long, ctypes.c_wchar_p,
                             POINTER(c_void_p))(
                enumerator, self._device_id, byref(device)
            )
            if hr < 0 or not device:
                raise WasapiError(
                    f"已指定的播放设备当前不可用 ({_hr(hr)}): {self._device_id}"
                )
            return device

        device = c_void_p()
        # IMMDeviceEnumerator::GetDefaultAudioEndpoint (slot 4)
        hr = _com_method(enumerator, 4, ctypes.c_long, ctypes.c_int,
                         ctypes.c_int, POINTER(c_void_p))(
            enumerator, eRender, eConsole, byref(device)
        )
        if hr < 0 or not device:
            raise WasapiError(f"GetDefaultAudioEndpoint: {_hr(hr)}")
        return device

    def _open_stream(self, device):
        """Negotiate a loopback format, best quality first.

        Returns ``(audio_client, capture_client, sample_kind)`` or
        ``(None, None, None)`` when every candidate failed.
        """
        candidates = []
        if self._target_rate:
            # Let Windows do the resampling (shared-mode auto conversion)
            autoconvert = (AUDCLNT_STREAMFLAGS_LOOPBACK
                           | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                           | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY)
            candidates.append((self._target_rate, 2, "float32", autoconvert,
                               f"{self._target_rate} Hz stereo (WASAPI resampled)"))
            candidates.append((self._target_rate, 1, "float32", autoconvert,
                               f"{self._target_rate} Hz mono (WASAPI resampled)"))
        # Fall back to the endpoint's own mix format
        candidates.append((None, None, None, AUDCLNT_STREAMFLAGS_LOOPBACK,
                           "endpoint mix format"))

        for rate, channels, kind, flags, description in candidates:
            try:
                client, capture, kind = self._try_format(
                    device, rate, channels, kind, flags
                )
            except WasapiError as exc:
                logger.debug(f"Loopback format rejected ({description}): {exc}")
                continue

            self.output_rate = rate or self.mix_rate
            self.format_desc = description
            logger.debug(f"Loopback format accepted: {description}")
            return client, capture, kind

        return None, None, None

    def _try_format(self, device, rate, channels, kind, flags):
        """Activate and initialise an IAudioClient with one format candidate."""
        audio_client = c_void_p()
        hr = _com_method(device, 3, ctypes.c_long, POINTER(GUID),
                         ctypes.c_uint32, c_void_p, POINTER(c_void_p))(
            device, byref(IID_IAudioClient), CLSCTX_ALL, None, byref(audio_client)
        )
        if hr < 0 or not audio_client:
            raise WasapiError(f"IAudioClient activation: {_hr(hr)}")

        format_buffer = None
        try:
            # Always read endpoint mix format metadata for diagnostics
            mix_ptr = c_void_p()
            mix_hr = _com_method(audio_client, 8, ctypes.c_long,
                                 POINTER(c_void_p))(audio_client, byref(mix_ptr))
            if mix_hr >= 0 and mix_ptr:
                try:
                    mix_fmt = ctypes.cast(mix_ptr, POINTER(WAVEFORMATEX)).contents
                    self.mix_rate = int(mix_fmt.nSamplesPerSec)
                    self.mix_channels = int(mix_fmt.nChannels)
                    if rate is None:
                        kind = self._sample_kind(mix_ptr)
                        if kind is None:
                            raise WasapiError("unsupported endpoint mix format")
                        channels = self.mix_channels
                        format_buffer = mix_ptr  # freed in finally below
                        initialize_ptr = mix_ptr
                        mix_ptr = None  # ownership moved to format_buffer
                finally:
                    if mix_ptr:
                        _ole32.CoTaskMemFree(mix_ptr)
            elif rate is None:
                raise WasapiError(f"GetMixFormat: {_hr(mix_hr)}")

            if rate is not None:
                fmt = WAVEFORMATEX(
                    wFormatTag=WAVE_FORMAT_IEEE_FLOAT,
                    nChannels=channels,
                    nSamplesPerSec=rate,
                    nAvgBytesPerSec=rate * channels * 4,
                    nBlockAlign=channels * 4,
                    wBitsPerSample=32,
                    cbSize=0,
                )
                # Keep a reference alive for the duration of Initialize
                format_buffer = fmt
                initialize_ptr = ctypes.cast(byref(fmt), c_void_p)

            # IAudioClient::Initialize (slot 3).
            # REFERENCE_TIME is LONGLONG: must be passed as c_longlong, not
            # c_long (32-bit on Windows).
            hr = _com_method(audio_client, 3, ctypes.c_long, ctypes.c_int,
                             ctypes.c_uint32, ctypes.c_longlong,
                             ctypes.c_longlong, c_void_p, c_void_p)(
                audio_client, AUDCLNT_SHAREMODE_SHARED, flags,
                BUFFER_DURATION_100NS, 0, initialize_ptr, None
            )
            if hr < 0:
                raise WasapiError(f"Initialize: {_hr(hr)}")

            # IAudioClient::GetService (slot 14)
            capture_client = c_void_p()
            hr = _com_method(audio_client, 14, ctypes.c_long, POINTER(GUID),
                             POINTER(c_void_p))(
                audio_client, byref(IID_IAudioCaptureClient), byref(capture_client)
            )
            if hr < 0 or not capture_client:
                raise WasapiError(f"GetService(IAudioCaptureClient): {_hr(hr)}")

            self._capture_channels = channels
            return audio_client, capture_client, kind

        except Exception:
            _release(audio_client)
            raise
        finally:
            if isinstance(format_buffer, c_void_p) and format_buffer:
                try:
                    _ole32.CoTaskMemFree(format_buffer)
                except Exception:
                    pass

    def _capture_loop(self, capture_client, sample_kind: str) -> None:
        """Read packets from the capture client until asked to stop."""
        get_next_packet_size = _com_method(
            capture_client, 5, ctypes.c_long, POINTER(ctypes.c_uint32)
        )
        get_buffer = _com_method(
            capture_client, 3, ctypes.c_long,
            POINTER(c_void_p), POINTER(ctypes.c_uint32),
            POINTER(ctypes.c_uint32), POINTER(ctypes.c_uint64),
            POINTER(ctypes.c_uint64),
        )
        release_buffer = _com_method(
            capture_client, 4, ctypes.c_long, ctypes.c_uint32
        )

        channels = getattr(self, "_capture_channels", 2)
        packet_size = ctypes.c_uint32(0)
        data_ptr = c_void_p()
        num_frames = ctypes.c_uint32(0)
        flags = ctypes.c_uint32(0)
        device_position = ctypes.c_uint64(0)
        qpc_position = ctypes.c_uint64(0)

        while not self._stop_event.is_set():
            hr = get_next_packet_size(capture_client, byref(packet_size))
            if hr < 0:
                self._disconnect_reason = f"GetNextPacketSize: {_hr(hr)}"
                logger.error(self._disconnect_reason)
                return

            if packet_size.value == 0:
                # Loopback delivers nothing while the endpoint is silent
                time.sleep(self.POLL_INTERVAL)
                continue

            while packet_size.value > 0 and not self._stop_event.is_set():
                hr = get_buffer(
                    capture_client, byref(data_ptr), byref(num_frames),
                    byref(flags), byref(device_position), byref(qpc_position),
                )
                if hr < 0:
                    self._disconnect_reason = f"GetBuffer: {_hr(hr)}"
                    logger.error(self._disconnect_reason)
                    return

                frames = num_frames.value
                try:
                    if frames:
                        if flags.value & AUDCLNT_BUFFERFLAGS_SILENT:
                            mono = np.zeros(frames, dtype=np.float32)
                        else:
                            mono = self._to_mono(
                                data_ptr, frames, channels, sample_kind
                            )
                        self.frames_captured += frames
                        if mono is not None and mono.size:
                            self._on_audio(mono)
                finally:
                    release_buffer(capture_client, frames)

                hr = get_next_packet_size(capture_client, byref(packet_size))
                if hr < 0:
                    self._disconnect_reason = f"GetNextPacketSize: {_hr(hr)}"
                    logger.error(self._disconnect_reason)
                    return

    # ── Helpers ──────────────────────────────────────────────────

    @staticmethod
    def _sample_kind(mix_format_ptr) -> Optional[str]:
        """Classify an endpoint mix format as float32, int16, int24 or int32."""
        fmt = ctypes.cast(mix_format_ptr, POINTER(WAVEFORMATEX)).contents
        if fmt.wFormatTag == WAVE_FORMAT_IEEE_FLOAT and fmt.wBitsPerSample == 32:
            return "float32"
        if fmt.wFormatTag == WAVE_FORMAT_PCM:
            if fmt.wBitsPerSample == 16:
                return "int16"
            if fmt.wBitsPerSample == 24:
                return "int24"
            if fmt.wBitsPerSample == 32:
                return "int32"
        if fmt.wFormatTag == WAVE_FORMAT_EXTENSIBLE and fmt.cbSize >= 22:
            sub = ctypes.cast(
                mix_format_ptr, POINTER(WAVEFORMATEXTENSIBLE)
            ).contents.SubFormat
            ieee_float = (sub.Data1 == 3 and sub.Data2 == 0 and sub.Data3 == 0x10)
            pcm = (sub.Data1 == 1 and sub.Data2 == 0 and sub.Data3 == 0x10)
            if ieee_float and fmt.wBitsPerSample == 32:
                return "float32"
            if pcm:
                if fmt.wBitsPerSample == 16:
                    return "int16"
                if fmt.wBitsPerSample == 24:
                    return "int24"
                if fmt.wBitsPerSample == 32:
                    return "int32"
        return None

    @staticmethod
    def _to_mono(data_ptr, frames: int, channels: int, sample_kind: str) -> np.ndarray:
        """Copy the native buffer and downmix it to mono float32."""
        channels = max(1, channels)
        count = frames * channels
        if sample_kind == "float32":
            buf = ctypes.cast(data_ptr, POINTER(ctypes.c_float * count)).contents
            arr = np.frombuffer(buf, dtype=np.float32).copy()
        elif sample_kind == "int32":
            buf = ctypes.cast(data_ptr, POINTER(ctypes.c_int32 * count)).contents
            arr = np.frombuffer(buf, dtype=np.int32).astype(np.float32)
            arr /= 2147483648.0
        elif sample_kind == "int24":
            raw = ctypes.cast(
                data_ptr, POINTER(ctypes.c_ubyte * (count * 3))
            ).contents
            b = np.frombuffer(raw, dtype=np.uint8).reshape(count, 3)
            # Sign-extend 24-bit little-endian PCM to int32
            shifted = (
                (b[:, 0].astype(np.int32) << 8)
                | (b[:, 1].astype(np.int32) << 16)
                | (b[:, 2].astype(np.int32) << 24)
            )
            arr = shifted.astype(np.float32) / 2147483648.0
        else:
            buf = ctypes.cast(data_ptr, POINTER(ctypes.c_int16 * count)).contents
            arr = np.frombuffer(buf, dtype=np.int16).astype(np.float32)
            arr /= 32768.0

        if channels > 1:
            arr = arr.reshape(-1, channels).mean(axis=1)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _friendlier_name(self, device) -> str:
        """Backwards-compatible wrapper around the module-level helper."""
        return _device_friendly_name(device)


def _device_friendly_name(device) -> str:
    """Best-effort friendly name of an IMMDevice (purely cosmetic)."""
    store = c_void_p()
    variant = _PROPVARIANT()
    try:
        # IMMDevice::OpenPropertyStore (slot 4)
        hr = _com_method(device, 4, ctypes.c_long, ctypes.c_uint32,
                         POINTER(c_void_p))(device, 0, byref(store))
        if hr < 0 or not store:
            return ""

        # IPropertyStore::GetValue (slot 5) for PKEY_Device_FriendlyName
        key = _PROPERTYKEY(PKEY_Device_FriendlyName,
                           PKEY_DEVICE_FRIENDLY_NAME_PID)
        hr = _com_method(store, 5, ctypes.c_long, POINTER(_PROPERTYKEY),
                         POINTER(_PROPVARIANT))(store, byref(key), byref(variant))
        if hr >= 0 and variant.vt == 31 and variant.pointer_value:  # VT_LPWSTR
            return ctypes.wstring_at(variant.pointer_value)
    except Exception as exc:  # noqa: BLE001 - naming is optional
        logger.debug(f"Could not read endpoint name: {exc}")
    finally:
        _release(store)
        try:
            _ole32.PropVariantClear(byref(variant))
        except Exception:
            pass
    return ""


def _device_id(device) -> str:
    """Stable endpoint id of an IMMDevice (IMMDevice::GetId, slot 5)."""
    out = c_void_p()
    try:
        hr = _com_method(device, 5, ctypes.c_long,
                         POINTER(c_void_p))(device, byref(out))
        if hr < 0 or not out.value:
            return ""
        value = ctypes.wstring_at(out.value)
        _ole32.CoTaskMemFree(out)
        return value
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"Could not read endpoint id: {exc}")
        return ""


def list_render_endpoints() -> list[RenderEndpoint]:
    """Enumerate the active playback endpoints loopback can capture.

    Returns an empty list — never raises — when the platform or the audio
    service cannot provide the information, so callers (menus, settings) can
    degrade gracefully instead of breaking the UI.
    """
    enumerator = None
    collection = None
    default_device = None
    com_initialised = False
    endpoints: list[RenderEndpoint] = []

    try:
        hr = ctypes.windll.ole32.CoInitializeEx(None, COINIT_MULTITHREADED)
        if hr in (0, 1):
            com_initialised = True
        elif hr != RPC_E_CHANGED_MODE:
            logger.warning(f"CoInitializeEx failed for endpoint listing: {_hr(hr)}")
            return []

        enumerator = c_void_p()
        hr = ctypes.windll.ole32.CoCreateInstance(
            byref(CLSID_MMDeviceEnumerator), None, CLSCTX_ALL,
            byref(IID_IMMDeviceEnumerator), byref(enumerator),
        )
        if hr < 0:
            logger.warning(f"MMDeviceEnumerator unavailable: {_hr(hr)}")
            return []

        # Which endpoint is currently the system default?
        default_id = ""
        default_device = c_void_p()
        hr = _com_method(enumerator, 4, ctypes.c_long, ctypes.c_int,
                         ctypes.c_int, POINTER(c_void_p))(
            enumerator, eRender, eConsole, byref(default_device)
        )
        if hr >= 0 and default_device:
            default_id = _device_id(default_device)

        # IMMDeviceEnumerator::EnumAudioEndpoints (slot 3)
        collection = c_void_p()
        hr = _com_method(enumerator, 3, ctypes.c_long, ctypes.c_int,
                         ctypes.c_uint32, POINTER(c_void_p))(
            enumerator, eRender, DEVICE_STATE_ACTIVE, byref(collection)
        )
        if hr < 0 or not collection:
            logger.warning(f"EnumAudioEndpoints failed: {_hr(hr)}")
            return []

        # IMMDeviceCollection::GetCount (slot 3)
        count = ctypes.c_uint32(0)
        hr = _com_method(collection, 3, ctypes.c_long,
                         POINTER(ctypes.c_uint32))(collection, byref(count))
        if hr < 0:
            return []

        for index in range(count.value):
            device = c_void_p()
            try:
                # IMMDeviceCollection::Item (slot 4)
                hr = _com_method(collection, 4, ctypes.c_long, ctypes.c_uint32,
                                 POINTER(c_void_p))(
                    collection, index, byref(device)
                )
                if hr < 0 or not device:
                    continue
                endpoint_id = _device_id(device)
                if not endpoint_id:
                    continue
                endpoints.append(RenderEndpoint(
                    endpoint_id=endpoint_id,
                    name=_device_friendly_name(device) or f"播放设备 {index}",
                    is_default=(endpoint_id == default_id),
                ))
            finally:
                _release(device)

        # Default endpoint first, then keep the system's own ordering
        endpoints.sort(key=lambda e: (not e.is_default,))
        return endpoints

    except Exception as exc:  # noqa: BLE001 - listing must never break the UI
        logger.warning(f"Could not enumerate render endpoints: {exc}")
        return []
    finally:
        _release(collection)
        _release(default_device)
        _release(enumerator)
        if com_initialised:
            try:
                ctypes.windll.ole32.CoUninitialize()
            except Exception:
                pass
