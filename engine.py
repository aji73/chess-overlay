"""Local Stockfish chess engine integration via python-chess."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import chess
import chess.engine

from paths import get_bundle_dir, get_exe_dir


class EngineError(RuntimeError):
    """Raised when Stockfish cannot evaluate a position."""


@dataclass(frozen=True)
class EngineAnalysis:
    """Structured Stockfish evaluation result for a chess position."""

    fen: str
    best_move_san: str
    best_move_uci: str
    eval_score: str
    centipawns: Optional[int]
    mate_in: Optional[int]
    pv_san: List[str]
    pv_formatted: str

    @property
    def move_squares(self) -> str:
        """Human-readable origin -> destination squares (e.g. 'g1 → f3', 'e7 → e8=Q')."""
        uci = self.best_move_uci
        if len(uci) < 4:
            return uci
        promo = f"={uci[4].upper()}" if len(uci) >= 5 else ""
        return f"{uci[:2]} → {uci[2:4]}{promo}"


def _is_executable_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if sys.platform == "win32":
        return True
    return os.access(path, os.X_OK)


def resolve_stockfish_path(explicit_path: Optional[str] = None) -> str:
    """Locate the Stockfish binary across Windows, macOS, Linux, and frozen bundles."""
    is_win = sys.platform == "win32"
    binary_name = "stockfish.exe" if is_win else "stockfish"
    bundle_dir = get_bundle_dir()
    exe_dir = get_exe_dir()
    source_dir = Path(__file__).resolve().parent

    candidates: List[Optional[str]] = [
        explicit_path,
        os.getenv("STOCKFISH_PATH"),
        str(bundle_dir / "bin" / binary_name),
        str(exe_dir / "bin" / binary_name),
        str(exe_dir / binary_name),
        str(source_dir / "bin" / binary_name),
        shutil.which(binary_name),
        shutil.which("stockfish"),
    ]

    if is_win:
        candidates.extend(
            [
                r"C:\Program Files\Stockfish\stockfish.exe",
                r"C:\stockfish\stockfish.exe",
            ]
        )
    else:
        candidates.extend(
            [
                "/opt/homebrew/bin/stockfish",
                "/usr/local/bin/stockfish",
                "/usr/games/stockfish",
                "/usr/bin/stockfish",
            ]
        )

    for candidate in candidates:
        if candidate:
            path = Path(candidate).expanduser()
            if _is_executable_file(path):
                return str(path)

    if is_win:
        raise FileNotFoundError(
            "Stockfish binary not found. Place stockfish.exe in a 'bin' folder next to "
            "the app, add it to PATH, or set STOCKFISH_PATH in your .env file."
        )
    raise FileNotFoundError(
        "Stockfish binary not found. Install it (e.g. `brew install stockfish`) "
        "and set STOCKFISH_PATH in your .env file."
    )


def format_score(pov_score: chess.engine.PovScore) -> tuple[str, Optional[int], Optional[int]]:
    """Format a python-chess PovScore from White's perspective."""
    white_score = pov_score.white()
    if white_score.is_mate():
        mate = white_score.mate()
        assert mate is not None
        if mate > 0:
            return f"Mate in {mate}", None, mate
        return f"-Mate in {abs(mate)}", None, mate

    cp = white_score.score()
    if cp is None:
        return "0.00", 0, None
    return f"{cp / 100.0:+.2f}", int(cp), None


class StockfishEngine:
    """Thread-safe wrapper around a persistent local Stockfish UCI process."""

    def __init__(
        self,
        stockfish_path: Optional[str] = None,
        default_time_limit: Optional[float] = None,
        default_depth: Optional[int] = None,
    ) -> None:
        self._explicit_path = stockfish_path
        self.default_time_limit = (
            default_time_limit
            if default_time_limit is not None
            else float(os.getenv("STOCKFISH_TIME_LIMIT", "0.5"))
        )
        self.default_depth = (
            default_depth
            if default_depth is not None
            else int(os.getenv("STOCKFISH_DEPTH", "18"))
        )
        self._engine: Optional[chess.engine.SimpleEngine] = None
        self._lock = threading.Lock()

    def _ensure_started(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            binary = resolve_stockfish_path(self._explicit_path)
            popen_kwargs = {}
            if sys.platform == "win32":
                # Prevent a flashing console window when launched from a windowed Windows .exe
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            self._engine = chess.engine.SimpleEngine.popen_uci(binary, **popen_kwargs)
        return self._engine

    def analyze(
        self,
        fen: str,
        time_limit: Optional[float] = None,
        depth: Optional[int] = None,
        pv_length: int = 4,
    ) -> EngineAnalysis:
        """Analyze a FEN position and return top move (SAN), eval score, and principal variation."""
        try:
            board = chess.Board(fen)
        except ValueError as exc:
            raise EngineError(f"Invalid FEN string: {exc}") from exc

        if board.is_game_over():
            outcome = board.outcome()
            reason = outcome.termination.name.replace("_", " ").title() if outcome else "Game Over"
            raise EngineError(f"No legal moves available ({reason}).")

        limit = chess.engine.Limit(
            time=time_limit if time_limit is not None else self.default_time_limit,
            depth=depth if depth is not None else self.default_depth,
        )

        with self._lock:
            engine = self._ensure_started()
            try:
                info = engine.analyse(board, limit)
            except chess.engine.EngineTerminatedError:
                # Restart once if the subprocess crashed unexpectedly
                self._engine = None
                engine = self._ensure_started()
                info = engine.analyse(board, limit)

        pv_moves = list(info.get("pv", []))[: max(1, pv_length)]
        if not pv_moves:
            raise EngineError("Stockfish did not return a principal variation for this position.")

        san_board = board.copy()
        pv_san: List[str] = []
        for move in pv_moves:
            if move not in san_board.legal_moves:
                break
            pv_san.append(san_board.san(move))
            san_board.push(move)

        if not pv_san:
            raise EngineError("Failed to convert Stockfish principal variation to SAN.")

        eval_str, cp, mate = format_score(info["score"])
        return EngineAnalysis(
            fen=board.fen(),
            best_move_san=pv_san[0],
            best_move_uci=pv_moves[0].uci(),
            eval_score=eval_str,
            centipawns=cp,
            mate_in=mate,
            pv_san=pv_san,
            pv_formatted=" ".join(pv_san),
        )

    def close(self) -> None:
        """Cleanly terminate the underlying Stockfish process."""
        with self._lock:
            if self._engine is not None:
                try:
                    self._engine.quit()
                except Exception:
                    pass
                finally:
                    self._engine = None

    def __enter__(self) -> "StockfishEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
