# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Interview Assistant (onedir mode)."""

from pathlib import Path

# SPECPATH is the directory containing this .spec file (set by PyInstaller)
PROJECT_DIR = Path(SPECPATH).absolute()

# ── Hidden imports (C extensions & dynamic imports) ──
hiddenimports = [
    # faster-whisper & sherpa-onnx native deps
    "faster_whisper",
    "ctranslate2",
    "sherpa_onnx",
    "tokenizers",
    "onnxruntime",
    "av",
    "av.libav",
    "tqdm",
    # HuggingFace
    "huggingface_hub",
    "hf_xet",
    "filelock",
    "fsspec",
    # Audio
    "sounddevice",
    "_sounddevice_data",
    "numpy",
    # LLM clients
    "anthropic",
    "openai",
    "httpx",
    "httpcore",
    "anyio",
    # Network
    "certifi",
    "idna",
    "h11",
    "h2",
    # Qt
    "PyQt6",
    "PyQt6.QtCore",
    "PyQt6.QtGui",
    "PyQt6.QtWidgets",
    "PyQt6.sip",
    # System
    "keyboard",
    "json",
    "sqlite3",
    "asyncio",
    "concurrent.futures",
    # Misc
    "click",
    "colorama",
    "yaml",
    "packaging",
    "distro",
    "jiter",
    "cffi",
]

# ── Data files ──
datas = []

# Qt stylesheet
style_src = PROJECT_DIR / "ui" / "resources" / "style.qss"
if style_src.exists():
    datas.append((str(style_src), "ui/resources"))

# Note: Whisper models (~150MB) are NOT bundled.
# The app downloads models automatically on first run via HuggingFace.
# To pre-bundle models, copy the data/models/ folder manually into the dist folder.

# ── Exclusions to reduce size ──
excludes = [
    "tkinter",
    "matplotlib",
    "scipy",
    "pandas",
    "torch",
    "tensorflow",
    "jedi",
    "IPython",
    "notebook",
    "pytest",
    "setuptools",
    "pip",
    "lib2to3",
    "pydoc",
]

a = Analysis(
    [str(PROJECT_DIR / "main.py")],
    pathex=[str(PROJECT_DIR)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="InterviewAssistant",  # ASCII only — avoids encoding issues
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # No console window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="InterviewAssistant",
)
