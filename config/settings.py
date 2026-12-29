"""Application settings management."""

from copy import deepcopy
import json
import os
from pathlib import Path
from typing import Any


SETTINGS_DIR = Path(os.path.expanduser("~")) / ".interview-assistant"
SETTINGS_FILE = SETTINGS_DIR / "settings.json"


DEFAULT_SETTINGS: dict[str, Any] = {
    "audio": {
        # Playback device to capture through WASAPI loopback.
        # None/"" = follow the current system default playback device (which
        # also means the app follows you when you switch output devices).
        # Otherwise a stable WASAPI endpoint id ({0.0.0.00000000}.{guid}).
        "output_device_id": None,
        # Name of the selected device, kept only so the UI can still tell the
        # user *what* they had chosen when that device is currently unplugged.
        "output_device_name": "",
        "sample_rate": 16000,
        "vad_sensitivity": 2,       # 0-3, higher = less sensitive
        "silence_timeout": 2.5,     # seconds of silence before end of segment
        "min_speech_duration": 0.5, # minimum speech segment in seconds
        "buffer_duration": 30.0,    # ring buffer duration in seconds
        # Microphone used for the "my own voice" capture mode.
        # None/"" = auto-detect a real microphone (Stereo Mix is excluded,
        # because the system default input device is often Stereo Mix).
        "mic_device_id": None,
        "mic_device_name": "",      # used to recover from PortAudio index shifts
        "mic_max_duration": 180.0,  # safety cap for one microphone utterance
        "mic_auto_resume": False,   # auto-resume system listening after mic stop
    },
    "stt": {
        "engine": "local",          # "local" or "cloud"
        "local": {
            "model_size": "tiny",   # tiny, base, small, medium, large-v3
            "device": "auto",       # auto, cpu, cuda
            "compute_type": "auto", # auto, float16, int8
            "hf_mirror": "",       # HuggingFace mirror (e.g. https://hf-mirror.com)
            "custom_hotwords": "", # Extra Whisper initial_prompt hotwords
        },
        "cloud": {
            "provider": "openai",   # openai (and compatible endpoints)
            "api_key": "",
            "base_url": "",         # optional OpenAI-compatible STT endpoint
            "language": "auto",     # auto, zh, en, ja, etc.
        },
    },
    "llm": {
        "provider": "claude",       # claude, openai, gemini, deepseek, custom
        "claude": {
            "api_key": "",
            "model": "claude-sonnet-4-5-20250929",
            "base_url": "https://api.anthropic.com",
        },
        "openai": {
            "api_key": "",
            "model": "gpt-4o",
            "base_url": "https://api.openai.com/v1",
        },
        "gemini": {
            "api_key": "",
            "model": "gemini-2.5-flash",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        },
        "deepseek": {
            "api_key": "",
            "model": "deepseek-chat",
            "base_url": "https://api.deepseek.com",
            "thinking_disabled": True,  # Disable deep thinking to get actual content
        },
        "custom": {
            "api_key": "",
            "model": "",
            "base_url": "",
        },
        "max_tokens": 2048,
        "temperature": 0.7,
        "answer_language": "auto",  # auto (follow STT), zh, ja, en, ko, de, fr, es
        "history_turns": 5,         # multi-turn memory rounds (0 = stateless)
        "streaming": True,          # stream tokens as they arrive
    },
    "ui": {
        "language": "zh",           # zh, en
        "always_on_top": True,
        "stealth_mode": True,       # WDA_EXCLUDEFROMCAPTURE (invisible to screen share)
        "window_opacity": 100,      # 50-100 (%)
        "hotkey": "ctrl+shift+a",
        "boss_hotkey": "ctrl+shift+h",
        "mic_hotkey": "ctrl+shift+m",
        "auto_mode": True,          # continuous auto-answer on VAD segment
        "minimize_to_tray": True,
    },
}


def get_settings_dir() -> Path:
    """Ensure settings directory exists and return it."""
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    return SETTINGS_DIR


def load_settings() -> dict[str, Any]:
    """Load settings from file, merging with defaults."""
    get_settings_dir()
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                user_settings = json.load(f)
            return _deep_merge(deepcopy(DEFAULT_SETTINGS), user_settings)
        except (json.JSONDecodeError, OSError):
            pass
    return deepcopy(DEFAULT_SETTINGS)


def save_settings(settings: dict[str, Any]) -> None:
    """Save settings to file."""
    get_settings_dir()
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2, ensure_ascii=False)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override dict into base dict."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result
