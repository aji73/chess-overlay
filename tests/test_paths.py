"""Unit tests for cross-platform path resolution and Windows Stockfish discovery."""

from __future__ import annotations

from pathlib import Path

import engine
import paths


def test_paths_when_not_frozen(monkeypatch) -> None:
    monkeypatch.delattr(paths.sys, "frozen", raising=False)
    assert paths.is_frozen() is False
    expected = Path(paths.__file__).resolve().parent
    assert paths.get_bundle_dir() == expected
    assert paths.get_exe_dir() == expected
    assert paths.get_user_data_dir() == expected


def test_paths_when_frozen_windows(monkeypatch, tmp_path: Path) -> None:
    meipass = tmp_path / "meipass"
    exe_dir = tmp_path / "app"
    appdata = tmp_path / "AppData" / "Roaming"
    meipass.mkdir(parents=True)
    exe_dir.mkdir(parents=True)

    monkeypatch.setattr(paths.sys, "frozen", True, raising=False)
    monkeypatch.setattr(paths.sys, "_MEIPASS", str(meipass), raising=False)
    monkeypatch.setattr(paths.sys, "executable", str(exe_dir / "StockfishOverlay.exe"))
    monkeypatch.setattr(paths.sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(appdata))

    assert paths.is_frozen() is True
    assert paths.get_bundle_dir() == meipass
    assert paths.get_exe_dir() == exe_dir
    assert paths.get_user_data_dir() == appdata / paths.APP_DIR_NAME


def test_resolve_stockfish_finds_bundled_windows_exe(monkeypatch, tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    sf_exe = bundle / "bin" / "stockfish.exe"
    sf_exe.parent.mkdir(parents=True)
    sf_exe.write_bytes(b"MZ")

    monkeypatch.setattr(engine.sys, "platform", "win32")
    monkeypatch.delenv("STOCKFISH_PATH", raising=False)
    monkeypatch.setattr(engine, "get_bundle_dir", lambda: bundle)
    monkeypatch.setattr(engine, "get_exe_dir", lambda: tmp_path / "other")
    monkeypatch.setattr(engine.shutil, "which", lambda _name: None)

    assert engine.resolve_stockfish_path() == str(sf_exe)
