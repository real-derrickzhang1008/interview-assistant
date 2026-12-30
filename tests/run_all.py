"""Run every verification suite and print one summary table.

Usage
-----
    python tests/run_all.py                  # headless + hardware suites
    python tests/run_all.py --with-audio     # also run the tone round-trip
    python tests/run_all.py --suite test_mic_mode_flow

Suites that need real audio devices skip themselves when none are present, so
this is safe to run on a build machine.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent

#: (module, description, needs audio hardware)
SUITES: list[tuple[str, str, bool]] = [
    ("test_mic_mode_flow", "microphone-mode state machine (43 checks)", False),
    ("test_ui_rendering", "button geometry + applied QSS colours", False),
    ("test_settings_roundtrip", "settings dialog round-trip", False),
    ("test_fixes_and_ux", "bug fixes & high-priority UX upgrades", False),
    ("test_realtime_stt_upgrade", "real-time Silero VAD, GPU Whisper, SenseVoice & glossary", False),
    ("test_output_device_selection", "capture-device picker + pinning", True),
    ("test_audio_routing", "capture routing + fallback chain", True),
    ("test_capture_stack", "integrated capture stack", True),
    ("test_app_real_audio", "app level, real audio layer", True),
    ("test_loopback_real_audio", "loopback carries real audio", True),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interview Assistant test runner")
    parser.add_argument(
        "--with-audio", action="store_true",
        help="allow suites to play a short test tone (needed for the "
             "loopback audio-content check)",
    )
    parser.add_argument(
        "--suite", action="append", default=[],
        help="only run the named suite(s); may be repeated",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    selected = [s for s in SUITES if not args.suite or s[0] in args.suite]
    if not selected:
        print(f"No suite matched {args.suite!r}. Known suites:")
        for name, _, _ in SUITES:
            print(f"  - {name}")
        return 2

    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if args.with_audio:
        env["IA_TEST_ALLOW_AUDIO"] = "1"

    rows: list[tuple[str, int, int, str, bool]] = []

    for name, description, hardware in selected:
        path = TESTS_DIR / f"{name}.py"
        if not path.exists():
            rows.append((name, 2, 0, "suite file missing", hardware))
            continue

        print(f"\n{'#' * 72}\n# {name} - {description}\n{'#' * 72}")
        try:
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", str(path)],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", env=env, timeout=600,
            )
            output = (proc.stdout or "") + (proc.stderr or "")
            print(output, end="")
            code = proc.returncode
        except subprocess.TimeoutExpired:
            output = ""
            code = 3
            print(f"!! {name} timed out after 600 s")

        failures = output.count("[FAIL]")
        summary = ""
        for line in output.splitlines():
            if "RESULT" in line:
                summary = line.strip()
        if not summary:
            tail = [ln for ln in output.strip().splitlines() if ln.strip()]
            summary = "crashed: " + (tail[-1][:60] if tail else "no output")

        rows.append((name, code, failures, summary, hardware))

    print(f"\n{'=' * 78}")
    print(f"{'suite':<26}{'exit':<6}{'FAIL':<6}result")
    print("-" * 78)
    for name, code, failures, summary, hardware in rows:
        tag = " (hw)" if hardware else ""
        print(f"{name + tag:<26}{code:<6}{failures:<6}{summary}")

    total_failures = sum(r[2] for r in rows)
    bad = [r[0] for r in rows if r[1] != 0 or r[2]]
    print("-" * 78)
    if bad:
        print(f"FAILED suites: {', '.join(bad)}  (total [FAIL] lines: {total_failures})")
        return 1
    print(f"ALL SUITES PASSED ({len(rows)} suites, 0 failures)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
