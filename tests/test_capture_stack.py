"""Integrated capture stack: routing, and audio actually flowing through it.

Requires real audio devices (skips otherwise).

The suite is split deliberately:

* **always** — route selection, stream format, buffer switching. These hold
  even when the machine is silent, and they are what broke when Zoom made
  Stereo Mix unopenable.
* **``--with-audio``** — anything asserting that audio *content* arrives. A
  WASAPI loopback stream legitimately delivers nothing while the render
  endpoint is idle, so those checks cannot run without something playing.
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

SIGNAL_FLOOR = 1e-6      # above this, the buffer holds real samples not zeros


def main() -> int:
    c = _harness.Checker("Integrated capture stack")
    if not _harness.audio_available(c):
        return c.finish()

    with_tone = _harness.tone_tests_allowed()
    cap = AudioCapture(sample_rate=16000, buffer_duration=30.0)
    levels: list[float] = []
    cap.set_level_callback(levels.append)

    c.section("system audio route (no sound required)")
    route = cap.start_system_audio()
    print(f"    route: {route}")
    c.check("loopback route chosen", cap._backend == "wasapi_loopback",
            str(cap._backend))
    c.check("stream runs at the 16 kHz we asked for",
            cap._stream_rate == 16000, str(cap._stream_rate))
    c.check("is_running reports True", cap.is_running)

    c.section("audio content reaches the pipeline")
    if with_tone:
        _harness.play_test_tone()
        time.sleep(1.2)
        import sounddevice as sd
        sd.stop()

        window = cap.get_recent_audio(1.0)
        peak = float(np.max(np.abs(window)))
        print(f"    level callbacks={len(levels)}  buffer peak={peak:.6f}")
        c.check("level callback fired", len(levels) > 0, f"{len(levels)} callbacks")
        c.check("ring buffer carries real samples", peak > SIGNAL_FLOOR,
                f"{peak:.6f}")
        dominant = _harness.dominant_frequency(window, 16000)
        print(f"    dominant frequency: {dominant:.1f} Hz")
        c.check("captured frequency matches what was played (1000 Hz)",
                abs(dominant - 1000.0) < 15.0, f"{dominant:.1f} Hz")
    else:
        c.skip("level callback / ring buffer / tone frequency",
               "needs --with-audio; a loopback endpoint delivers nothing "
               "while the machine is silent")

    c.section("recording sink on the loopback backend")
    if with_tone:
        _harness.play_test_tone(seconds=0.6)
        cap.begin_recording()
        time.sleep(1.0)
        recorded = cap.end_recording()
        import sounddevice as sd
        sd.stop()
        c.check("recording sink captured audio", len(recorded) > 0,
                f"{len(recorded)} samples")
    else:
        c.skip("recording sink on loopback", "needs --with-audio")

    c.section("microphone backend delivers buffers even while silent")
    mic = AudioCapture.find_microphone_device()
    cap.switch_device(mic)
    c.check("microphone uses the sounddevice backend",
            cap._backend == "sounddevice", str(cap._backend))
    c.check("still running after switch", cap.is_running)
    c.check("buffer cleared during the switch",
            float(np.max(np.abs(cap.get_recent_audio(30.0)))) == 0.0)

    cap.begin_recording()
    time.sleep(1.0)
    mic_audio = cap.end_recording()
    c.check("microphone sink captures ~1 s", 12000 < len(mic_audio) < 20000,
            f"{len(mic_audio)} samples")
    c.check("microphone audio is float32", mic_audio.dtype == np.float32,
            str(mic_audio.dtype))
    c.check("microphone delivers buffers even in a silent room",
            len(mic_audio) > 0, f"{len(mic_audio)} samples")
    cap.stop()
    c.check("stopped", not cap.is_running)

    c.section("a second instance also prefers loopback")
    cap2 = AudioCapture(sample_rate=16000)
    cap2.start_system_audio()
    c.check("loopback chosen on a fresh instance",
            cap2._backend == "wasapi_loopback", f"backend={cap2._backend}")
    cap2.stop()

    return c.finish()


if __name__ == "__main__":
    sys.exit(main())
