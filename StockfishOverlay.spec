# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building a standalone Stockfish Overlay executable."""

import sys
from pathlib import Path

project_root = Path(SPECPATH)
is_win = sys.platform == "win32"

binaries = []
stockfish_bin = project_root / "bin" / ("stockfish.exe" if is_win else "stockfish")
if stockfish_bin.is_file():
    binaries.append((str(stockfish_bin), "bin"))

hiddenimports = [
    "PyQt6.QtSvg",
    "PyQt6.QtWidgets",
    "PyQt6.QtGui",
    "PyQt6.QtCore",
    "pynput.keyboard",
    "pynput.mouse",
]

if is_win:
    hiddenimports.extend(
        [
            "pynput.keyboard._win32",
            "pynput.mouse._win32",
            "mss.windows",
        ]
    )

excludes = [
    "google.genai",
    "pytest",
    "tkinter",
]

a = Analysis(
    ["main.py"],
    pathex=[str(project_root)],
    binaries=binaries,
    datas=[],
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
    name="StockfishOverlay",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
