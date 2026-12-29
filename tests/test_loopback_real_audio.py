"""Does WASAPI loopback really carry system audio?

Plays a -60 dBFS tone (effectively inaudible) to the default output and checks
that the loopback reproduces exactly that frequency, which distinguishes a
working capture from a stream that merely opens and delivers silence.

This suite only runs with ``--with-audio`` (or ``IA_TEST_ALLOW_AUDIO=1``),
because it makes the machine produce sound.
"""

from __future__ import annotations

import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _harness
_harness.bootstrap()

import numpy as np

from core.audio.wasapi_loopback import WasapiLoopbackCapture

TONE_HZ = 1000.0
AMPLITUDE = 0.001          # -60 dBFS


def main() -> int:
    c = _harness.Checker("WASAPI loopback carries real system audio")
    if not _harness.audio_available(c):
        return c.finish()

    if not _harness.tone_tests_allowed():
        c.skip("tone round-trip",
               "needs --with-audio (this test makes the machine play a sound)")
        return c.finish()

    collected: list[np.ndarray] = []
    lock = threading.Lock()

    def on_audio(mono):
        with lock:
            collected.append(mono)

    cap = WasapiLoopbackCapture(on_audio=on_audio)
    c.section("baseline")
    cap.start()
    print(f"    tapping {cap.device_name} @ {cap.output_rate} Hz "
          f"({cap.format_desc})")
    c.check("loopback opened", cap.is_running)
    time.sleep(1.5)
    with lock:
        base = np.concatenate(collected) if collected else np.zeros(0, np.float32)
        collected.clear()
    base_peak = float(np.max(np.abs(base))) if base.size else 0.0
    print(f"    baseline peak = {base_peak:.6f}")

    c.section(f"play {TONE_HZ:.0f} Hz @ {AMPLITUDE} (-60 dBFS)")
    _harness.play_test_tone(amplitude=AMPLITUDE, frequency=TONE_HZ)
    time.sleep(1.2)
    import sounddevice as sd
    sd.stop()

    with lock:
        during = np.concatenate(collected) if collected else np.zeros(0, np.float32)
        collected.clear()
    cap.stop()

    peak = float(np.max(np.abs(during))) if during.size else 0.0
    print(f"    captured {during.size} frames; peak={peak:.6f}; "
          f"ratio={peak / base_peak if base_peak else float('inf'):.1f}x")

    c.check("loopback delivered audio", during.size > 0)
    c.check("signal rose clearly above baseline",
            peak > max(base_peak * 3, 0.0004), f"{peak:.6f}")

    dominant = _harness.dominant_frequency(during, cap.output_rate)
    print(f"    dominant frequency = {dominant:.1f} Hz (expected {TONE_HZ:.0f})")
    c.check("captured tone is the frequency we played",
            abs(dominant - TONE_HZ) < 12.0, f"{dominant:.1f} Hz")

    return c.finish()


if __name__ == "__main__":
    sys.exit(main())
