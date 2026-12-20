"""Entry point for the Compact Local Stockfish Chess Analysis Overlay."""

from __future__ import annotations

import argparse
import logging
import sys

from dotenv import load_dotenv

from engine import EngineError, StockfishEngine
from paths import get_exe_dir, get_user_data_dir, is_frozen


def run_cli_fen(fen: str) -> int:
    """Analyze a single FEN string in the terminal using local Stockfish (no API calls)."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    with StockfishEngine() as engine:
        analysis = engine.analyze(fen)

    print(f"FEN:        {analysis.fen}")
    print(f"Best Move:  {analysis.best_move_san} ({analysis.move_squares})")
    print(f"Eval Score: {analysis.eval_score}")
    print(f"Line:       {analysis.pv_formatted}")
    return 0


def run_overlay() -> int:
    """Launch the compact, transparent, always-on-top PyQt6 Stockfish overlay."""
    from PyQt6.QtWidgets import QApplication

    from capture import BoardRecognizer
    from overlay import ChessOverlayWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Stockfish Overlay")

    recognizer = BoardRecognizer()
    engine = StockfishEngine()

    window = ChessOverlayWindow(
        recognizer=recognizer,
        engine=engine,
    )
    app.aboutToQuit.connect(engine.close)
    window.show()
    return app.exec()


def _load_env_files() -> None:
    """Load .env from next to the executable, user data dir, or current working directory."""
    for env_path in (get_exe_dir() / ".env", get_user_data_dir() / ".env"):
        if env_path.is_file():
            load_dotenv(env_path, override=False)
    load_dotenv(override=False)


def _show_fatal_error(message: str) -> None:
    print(f"Error: {message}", file=sys.stderr)
    if is_frozen():
        try:
            from PyQt6.QtWidgets import QApplication, QMessageBox

            app = QApplication.instance() or QApplication(sys.argv)
            QMessageBox.critical(None, "Stockfish Overlay Error", message)
            _ = app
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    _load_env_files()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Compact local chess analysis overlay powered by Stockfish."
    )
    parser.add_argument(
        "--fen",
        type=str,
        default=None,
        help="Optional FEN string to analyze directly in the CLI without launching the GUI.",
    )
    args = parser.parse_args(argv)

    try:
        if args.fen:
            return run_cli_fen(args.fen)
        return run_overlay()
    except (EngineError, FileNotFoundError) as exc:
        _show_fatal_error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
