"""Choosing which playback device is captured (WASAPI loopback).

Requires real audio devices for the capture parts (skips otherwise). The
device-list and widget parts only need Windows audio endpoints to be
enumerable, and degrade to a skip when there are none.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _harness
_harness.bootstrap()

from PyQt6.QtWidgets import QApplication

from config.settings import load_settings
from core.audio.capture import AudioCapture
from ui.device_combo import AUTO_LABEL, OutputDeviceComboBox
from ui.settings_dialog import SettingsDialog


def main() -> int:
    c = _harness.Checker("Output device selection")
    if not _harness.is_windows():
        c.skip("output device selection", "Windows only")
        return c.finish()

    app = QApplication(sys.argv)  # noqa: F841 - needed before any QWidget

    # ── Enumeration ──
    c.section("render endpoint enumeration")
    endpoints = AudioCapture.list_render_endpoints()
    for endpoint in endpoints:
        print(f"    {endpoint.label()}")
        print(f"        {endpoint.endpoint_id}")

    if not endpoints:
        c.skip("render endpoints", "no active playback devices reported")
    else:
        c.check("at least one playback endpoint is listed", len(endpoints) >= 1,
                f"{len(endpoints)}")
        c.check("all names are non-empty",
                all(e.name.strip() for e in endpoints))
        c.check("all ids use the Windows endpoint format",
                all(e.endpoint_id.startswith("{") and "}." in e.endpoint_id
                    for e in endpoints))
        c.check("at most one endpoint is marked default",
                sum(1 for e in endpoints if e.is_default) <= 1,
                f"{sum(1 for e in endpoints if e.is_default)} marked")
        c.check("ids are unique",
                len({e.endpoint_id for e in endpoints}) == len(endpoints))
        if any(e.is_default for e in endpoints):
            c.check("the default endpoint is listed first",
                    endpoints[0].is_default, endpoints[0].label())

    # ── Widget ──
    c.section("device picker widget")
    combo = OutputDeviceComboBox()
    c.check("auto entry is present and first",
            combo.itemText(0) == AUTO_LABEL and combo.itemData(0) is None,
            combo.itemText(0))
    c.check("auto is selected by default", combo.currentData() is None,
            str(combo.currentData()))
    c.check("every enumerated endpoint is offered",
            combo.count() == 1 + len(endpoints),
            f"combo={combo.count()} endpoints={len(endpoints)}")

    captured: list[tuple] = []
    combo.device_changed.connect(lambda i, n: captured.append((i, n)))

    if endpoints:
        target = endpoints[-1]
        index = combo.findData(target.endpoint_id)
        combo.setCurrentIndex(index)
        c.check("selecting a device emits the change",
                captured and captured[-1][0] == target.endpoint_id,
                str(captured[-1] if captured else None))
        c.check("emitted name matches the device",
                captured and captured[-1][1] == target.name,
                str(captured[-1][1] if captured else None))
        c.check("current_endpoint_id reports the selection",
                combo.current_endpoint_id() == target.endpoint_id)

        # A stored device that is no longer attached must stay visible
        combo.set_selection("{0.0.0.00000000}.{deadbeef-dead-beef-dead-beefdeadbeef}",
                            "已拔掉的耳机")
        c.check("unavailable selection is kept, not silently dropped",
                combo.currentData() == "{0.0.0.00000000}.{deadbeef-dead-beef-dead-beefdeadbeef}",
                str(combo.currentData()))
        c.check("unavailable selection shows a warning label",
                "不可用" in combo.currentText() and "已拔掉的耳机" in combo.currentText(),
                combo.currentText())

    combo.set_selection(None)
    c.check("switching back to auto clears the id",
            combo.current_endpoint_id() is None, str(combo.current_endpoint_id()))

    # ── Settings round-trip ──
    c.section("settings persistence")
    settings = load_settings()
    dialog = SettingsDialog(settings, "zh")
    c.check("settings dialog exposes the capture device picker",
            dialog.output_device.count() >= 1, f"{dialog.output_device.count()} items")

    if endpoints:
        target = endpoints[-1]
        dialog.output_device.setCurrentIndex(
            dialog.output_device.findData(target.endpoint_id)
        )
        dialog._save_and_accept()
        saved = dialog.get_settings()
        c.check("saved endpoint id matches the selection",
                saved["audio"]["output_device_id"] == target.endpoint_id,
                str(saved["audio"]["output_device_id"]))
        c.check("saved endpoint name matches",
                saved["audio"]["output_device_name"] == target.name,
                str(saved["audio"]["output_device_name"]))

        reopened = SettingsDialog(saved, "zh")
        c.check("selection restored when reopening",
                reopened.output_device.current_endpoint_id() == target.endpoint_id,
                str(reopened.output_device.current_endpoint_id()))

    auto_dialog = SettingsDialog(load_settings(), "zh")
    auto_dialog.output_device.set_selection(None)
    auto_dialog._save_and_accept()
    c.check("auto saves as None (not an empty string)",
            auto_dialog.get_settings()["audio"]["output_device_id"] is None,
            repr(auto_dialog.get_settings()["audio"]["output_device_id"]))

    # ── Capture pinning ──
    c.section("capturing a pinned device")
    if not _harness.audio_available(c):
        return c.finish()

    auto_cap = AudioCapture(sample_rate=16000)
    auto_route = auto_cap.start_system_audio()
    print(f"    auto route  : {auto_route}")
    c.check("auto mode follows the default endpoint",
            auto_cap._backend == "wasapi_loopback"
            and not auto_cap.output_endpoint_fell_back,
            auto_route)
    default_route = auto_route
    auto_cap.stop()

    non_default = next((e for e in endpoints if not e.is_default), None)
    if non_default is None:
        c.skip("pinned capture on a non-default endpoint",
               "only one playback endpoint is present")
    else:
        pinned = AudioCapture(sample_rate=16000)
        pinned.output_endpoint_id = non_default.endpoint_id
        route = pinned.start_system_audio()
        print(f"    pinned route: {route}")
        c.check("pinned capture works", pinned._backend == "wasapi_loopback", route)
        c.check("route names the chosen device", non_default.name in route, route)
        c.check("did not fall back", not pinned.output_endpoint_fell_back)
        c.check("captured endpoint is the requested one",
                pinned._loopback.endpoint_id == non_default.endpoint_id)
        c.check("pinned route differs from the auto route",
                route != default_route, f"{route!r} vs {default_route!r}")
        pinned.stop()

    bogus = AudioCapture(sample_rate=16000)
    bogus.output_endpoint_id = "{0.0.0.00000000}.{deadbeef-dead-beef-dead-beefdeadbeef}"
    route = bogus.start_system_audio()
    print(f"    bogus route : {route}")
    c.check("an unavailable endpoint falls back instead of failing",
            bogus.is_running and bogus._backend == "wasapi_loopback", route)
    c.check("the fallback is reported to the caller",
            bogus.output_endpoint_fell_back is True)
    c.check("fallback lands on the default endpoint",
            route == default_route, f"{route!r} vs {default_route!r}")
    bogus.stop()

    return c.finish()


if __name__ == "__main__":
    sys.exit(main())
