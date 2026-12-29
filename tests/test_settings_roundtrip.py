"""Settings dialog: the microphone options round-trip correctly.

Checks that the microphone device list never offers a Stereo Mix endpoint
(which would silently capture system audio instead of the user's voice), that
values survive save/reopen, and that a stale device id degrades to "auto"
rather than crashing.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _harness
_harness.bootstrap()

from PyQt6.QtWidgets import QApplication

from config.settings import load_settings
from ui.settings_dialog import SettingsDialog


def main() -> int:
    app = QApplication(sys.argv)   # noqa: F841 - required before any QWidget

    c = _harness.Checker("Settings dialog round-trip")

    settings = load_settings()
    print(f"loaded settings: mic_device_id={settings['audio'].get('mic_device_id')!r} "
          f"mic_max_duration={settings['audio'].get('mic_max_duration')!r}")

    dialog = SettingsDialog(settings, "zh")
    items = [(dialog.mic_device.itemText(i), dialog.mic_device.itemData(i))
             for i in range(dialog.mic_device.count())]

    c.section("microphone device list")
    for text, data in items:
        print(f"    data={data!r}  {text}")
    c.check("combo has an auto entry with data None", items[0][1] is None, items[0][0])
    c.check("combo lists more than just auto", len(items) > 1, f"{len(items)} entries")
    c.check("no Stereo Mix / loopback entry is offered",
            not any("stereo mix" in t.lower() or "混音" in t for t, _ in items))
    c.check("current selection defaults to auto",
            dialog.mic_device.currentData() is None,
            str(dialog.mic_device.currentData()))
    c.check("max duration defaults to 180", dialog.mic_max_duration.value() == 180,
            str(dialog.mic_max_duration.value()))

    c.section("save round-trip")
    target_index = 1
    target_id = dialog.mic_device.itemData(target_index)
    dialog.mic_device.setCurrentIndex(target_index)
    dialog.mic_max_duration.setValue(90)
    dialog._save_and_accept()

    saved = dialog.get_settings()
    c.check("saved mic_device_id matches the selection",
            saved["audio"]["mic_device_id"] == target_id,
            f"{saved['audio']['mic_device_id']!r} vs {target_id!r}")
    c.check("saved mic_max_duration is a float",
            isinstance(saved["audio"]["mic_max_duration"], float),
            repr(saved["audio"]["mic_max_duration"]))
    c.check("saved max duration value",
            saved["audio"]["mic_max_duration"] == 90.0,
            str(saved["audio"]["mic_max_duration"]))
    c.check("other audio settings untouched",
            saved["audio"]["vad_sensitivity"] == settings["audio"]["vad_sensitivity"]
            and saved["audio"]["silence_timeout"] == settings["audio"]["silence_timeout"])

    reopened = SettingsDialog(saved, "zh")
    c.check("selection restored when reopening",
            reopened.mic_device.currentData() == target_id,
            str(reopened.mic_device.currentData()))
    c.check("duration restored when reopening",
            reopened.mic_max_duration.value() == 90,
            str(reopened.mic_max_duration.value()))

    c.section("robustness")
    stale = load_settings()
    stale["audio"]["mic_device_id"] = 99999
    stale_dialog = SettingsDialog(stale, "zh")
    c.check("stale device id falls back to auto",
            stale_dialog.mic_device.currentData() is None,
            str(stale_dialog.mic_device.currentData()))
    c.check("stale settings do not crash the dialog", True)

    return c.finish()


if __name__ == "__main__":
    sys.exit(main())
