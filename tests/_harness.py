"""Shared helpers for the Interview Assistant verification suites.

These suites are plain scripts with no test-framework dependency. Each one can
be run on its own, or all together via ``python tests/run_all.py``.

Two kinds of suite exist:

* **headless** — device I/O, STT and the LLM are faked, so the state machine,
  settings round-trip and UI rendering can be checked deterministically and
  without touching real hardware.
* **hardware** — they drive the real capture stack. They skip themselves when
  no audio device is available, and any suite that needs to *play* a sound
  additionally requires the ``--with-audio`` opt-in, because taking over the
  speakers during a live interview would be unacceptable.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Callable, Optional

#: Repository root (the directory containing ``main.py``).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Environment variable equivalent of the ``--with-audio`` flag.
ENV_ALLOW_AUDIO = "IA_TEST_ALLOW_AUDIO"


def bootstrap() -> None:
    """Make the project importable and force Qt's offscreen platform.

    Must be called before importing PyQt6 or anything from the project.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


class Checker:
    """Collects PASS/FAIL results and prints a final summary."""

    def __init__(self, title: str) -> None:
        self.title = title
        self.results: list[bool] = []
        print("=" * 72)
        print(title)
        print("=" * 72)

    def section(self, title: str) -> None:
        print()
        print(f"--- {title} " + "-" * max(0, 66 - len(title)))

    def check(self, label: str, condition, detail: str = "") -> bool:
        ok = bool(condition)
        self.results.append(ok)
        line = f"[{'PASS' if ok else 'FAIL'}] {label}"
        if detail:
            line += f"  -- {detail}"
        print(line, flush=True)
        return ok

    def skip(self, label: str, why: str = "") -> None:
        print(f"[SKIP] {label}" + (f"  -- {why}" if why else ""), flush=True)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if not r)

    def finish(self) -> int:
        """Print the summary and return a process exit code."""
        passed = len(self.results) - self.failed
        total = len(self.results)
        print()
        print("=" * 72)
        print(f"RESULT: {passed}/{total} checks passed")
        print("=" * 72)
        return 0 if self.failed == 0 else 1


# ── Qt event-loop helpers ────────────────────────────────────────

def pump(app, seconds: float) -> None:
    """Keep the Qt event loop alive for ``seconds``."""
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def wait_for(app, condition: Callable[[], bool], timeout: float = 15.0) -> bool:
    """Pump the event loop until ``condition`` holds or the timeout expires."""
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.02)
    return False


# ── Environment gating ───────────────────────────────────────────

def is_windows() -> bool:
    return sys.platform.startswith("win")


def tone_tests_allowed(argv: Optional[list[str]] = None) -> bool:
    """True when the user explicitly allowed suites to play a test tone."""
    argv = sys.argv if argv is None else argv
    if "--with-audio" in argv:
        return True
    return os.environ.get(ENV_ALLOW_AUDIO, "") == "1"


def audio_available(checker: Checker) -> bool:
    """Report and return whether real audio hardware is usable here."""
    if not is_windows():
        checker.skip("audio hardware checks", "Windows only")
        return False
    try:
        import sounddevice as sd
    except Exception as exc:  # noqa: BLE001
        checker.skip("audio hardware checks", f"sounddevice unavailable: {exc}")
        return False
    try:
        if not sd.query_devices():
            checker.skip("audio hardware checks", "no audio devices reported")
            return False
    except Exception as exc:  # noqa: BLE001
        checker.skip("audio hardware checks", f"{type(exc).__name__}: {exc}")
        return False
    return True


def play_test_tone(amplitude: float = 0.001, seconds: float = 0.5,
                   frequency: float = 1000.0, rate: int = 44100) -> None:
    """Play a tone to the default output asynchronously.

    Defaults to -60 dBFS, which is effectively inaudible yet far above the
    audio engine's dither floor, so the loopback capture can still detect it.
    """
    import numpy as np
    import sounddevice as sd

    t = np.arange(int(rate * seconds), dtype=np.float32) / rate
    tone = (amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    sd.play(tone, samplerate=rate)


def dominant_frequency(samples, rate: int) -> float:
    """Dominant non-DC frequency of a 1-D float array."""
    import numpy as np

    seg = np.asarray(samples, dtype=np.float32)
    if seg.size > 16384:
        seg = seg[:16384]
    if seg.size < 512:
        return 0.0
    windowed = seg * np.hanning(len(seg))
    spectrum = np.abs(np.fft.rfft(windowed))
    spectrum[:5] = 0.0          # ignore DC and sub-bass bins
    freqs = np.fft.rfftfreq(len(seg), 1.0 / rate)
    return float(freqs[int(np.argmax(spectrum))])
