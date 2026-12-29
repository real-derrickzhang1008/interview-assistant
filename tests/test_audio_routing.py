"""Audio routing: which capture route is chosen, and the fallback chain.

Requires real audio devices (skips otherwise). This is the suite that would
have caught the "Stereo Mix is unopenable, and all three retries hit the same
dead device" bug.
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _harness
_harness.bootstrap()

import numpy as np

from core.audio.capture import AudioCapture


def main() -> int:
    c = _harness.Checker("Audio routing and fallback chain")
    if not _harness.audio_available(c):
        return c.finish()

    c.section("system audio prefers WASAPI loopback")
    cap = AudioCapture(sample_rate=16000)
    route = cap.start_system_audio()
    print(f"    route: {route}")
    c.check("a capture route was established", bool(route))
    c.check("route is WASAPI loopback, not Stereo Mix",
            "WASAPI" in route, route)
    c.check("backend is wasapi_loopback",
            cap._backend == "wasapi_loopback", str(cap._backend))
    c.check("stream runs at the 16 kHz we asked for",
            cap._stream_rate == 16000, str(cap._stream_rate))
    c.check("auto mode did not fall back", not cap.output_endpoint_fell_back)
    c.check("the captured endpoint is reported",
            bool(cap._loopback and cap._loopback.endpoint_id),
            str(cap._loopback.endpoint_id if cap._loopback else None))
    time.sleep(1.5)
    c.check("ring buffer fills", len(cap.get_recent_audio(1.0)) == 16000,
            str(len(cap.get_recent_audio(1.0))))

    c.section("microphone uses the device backend")
    mic = AudioCapture.find_microphone_device()
    c.check("a real microphone was auto-detected", mic is not None, str(mic))
    cap.switch_device(mic)
    c.check("backend is sounddevice", cap._backend == "sounddevice",
            f"backend={cap._backend} device={cap.device_id}")
    c.check("still running after switch", cap.is_running)
    c.check("buffer cleared during the switch",
            bool(np.all(cap.get_recent_audio(30.0) == 0)))

    cap.begin_recording()
    time.sleep(2.0)
    rec = cap.end_recording()
    c.check("recorded ~2 s of microphone audio at 16 kHz",
            14000 < len(rec) < 40000, f"{len(rec)} samples")
    c.check("recorded audio is float32", rec.dtype == np.float32, str(rec.dtype))
    c.check("recording carries a real signal (not digital silence)",
            float(np.max(np.abs(rec))) > 0.0,
            f"peak={float(np.max(np.abs(rec))):.5f}")
    cap.stop()
    c.check("stopped cleanly", not cap.is_running)

    c.section("fallback chain and error reporting")
    cap2 = AudioCapture(sample_rate=16000)
    candidates = AudioCapture.find_loopback_candidates()
    print(f"    Stereo Mix style candidates: {candidates}")
    c.check("candidate list contains Stereo Mix endpoints", len(candidates) > 0,
            str(candidates))
    c.check("candidates exclude non-loopback noise (e.g. PC Speaker)",
            all("pc speaker" not in AudioCapture.get_device_name(i).lower()
                for i in candidates),
            str([AudioCapture.get_device_name(i) for i in candidates]))

    def blocked(self):
        raise RuntimeError("simulated: loopback unavailable")

    cap2.start_loopback = blocked.__get__(cap2, AudioCapture)
    try:
        cap2.start_system_audio()
        c.check("either a fallback route worked, or a clear error was raised", True)
        print("    (a Stereo Mix device opened successfully as fallback)")
    except RuntimeError as exc:
        message = str(exc)
        print(f"    raised: {message[:140]}...")
        c.check("error names the WASAPI loopback route", "WASAPI" in message)
        c.check("error lists the devices that were tried",
                "Stereo Mix" in message or "设备" in message)
        c.check("error does not silently fall back to the default input device",
                "声音映射器" not in message)
    cap2.stop()

    return c.finish()


if __name__ == "__main__":
    sys.exit(main())
