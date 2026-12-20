"""Cross-platform path helpers supporting both source runs and PyInstaller executables."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DIR_NAME = "StockfishOverlay"


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller (or similar) frozen bundle."""
    return bool(getattr(sys, "frozen", False))


def get_bundle_dir() -> Path:
    """Return the directory containing bundled read-only assets (e.g. Stockfish binary)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def get_exe_dir() -> Path:
    """Return the directory containing the running executable (or project root in dev)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def get_user_data_dir() -> Path:
    """Return a persistent writable directory for config and calibrated piece templates.

    When running from source, this remains the project root so local development and
    tests keep their existing layout. When running as a frozen executable, it uses the
    OS-standard user data directory (e.g. %APPDATA%\\StockfishOverlay on Windows).
    """
    if not is_frozen():
        return Path(__file__).resolve().parent

    if sys.platform == "win32":
        base = Path(os.getenv("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        return base / APP_DIR_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_DIR_NAME
    base = Path(os.getenv("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return base / "stockfish-overlay"
