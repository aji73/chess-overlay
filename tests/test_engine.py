"""Unit tests for Stockfish engine integration."""

from __future__ import annotations

import chess
import chess.engine
import pytest

from engine import EngineAnalysis, EngineError, StockfishEngine, format_score, resolve_stockfish_path


SCHOLARS_MATE_FEN = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"


class _FakeUCIProcess:
    """Minimal mock mimicking chess.engine.SimpleEngine.analyse for offline tests."""

    def __init__(self, moves_uci: list[str], score: chess.engine.PovScore) -> None:
        self._moves = [chess.Move.from_uci(u) for u in moves_uci]
        self._score = score
        self.closed = False

    def analyse(self, board: chess.Board, limit: chess.engine.Limit):
        return {"pv": self._moves, "score": self._score}

    def quit(self) -> None:
        self.closed = True


def test_format_score_centipawns_and_mate() -> None:
    cp_pos = chess.engine.PovScore(chess.engine.Cp(145), chess.WHITE)
    assert format_score(cp_pos) == ("+1.45", 145, None)

    cp_neg_from_black = chess.engine.PovScore(chess.engine.Cp(230), chess.BLACK)
    assert format_score(cp_neg_from_black) == ("-2.30", -230, None)

    mate_white = chess.engine.PovScore(chess.engine.Mate(3), chess.WHITE)
    assert format_score(mate_white) == ("Mate in 3", None, 3)

    mate_black = chess.engine.PovScore(chess.engine.Mate(2), chess.BLACK)
    assert format_score(mate_black) == ("-Mate in 2", None, -2)


def test_engine_analyze_with_mock_process() -> None:
    eng = StockfishEngine()
    fake = _FakeUCIProcess(
        moves_uci=["h5f7"],
        score=chess.engine.PovScore(chess.engine.Mate(1), chess.WHITE),
    )
    eng._engine = fake  # type: ignore[assignment]

    result = eng.analyze(SCHOLARS_MATE_FEN)
    assert isinstance(result, EngineAnalysis)
    assert result.best_move_san == "Qxf7#"
    assert result.best_move_uci == "h5f7"
    assert result.move_squares == "h5 → f7"
    assert result.eval_score == "Mate in 1"
    assert result.mate_in == 1
    assert result.pv_san == ["Qxf7#"]

    eng.close()
    assert fake.closed is True


def test_engine_rejects_invalid_fen_and_game_over() -> None:
    eng = StockfishEngine()
    with pytest.raises(EngineError, match="Invalid FEN"):
        eng.analyze("not-a-valid-fen")

    # Scholar's mate already delivered (checkmate)
    mate_fen = "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"
    with pytest.raises(EngineError, match="No legal moves"):
        eng.analyze(mate_fen)


def test_live_stockfish_if_available() -> None:
    try:
        binary = resolve_stockfish_path()
    except FileNotFoundError:
        pytest.skip("Local Stockfish binary not installed in this environment")

    with StockfishEngine(stockfish_path=binary, default_time_limit=0.3, default_depth=14) as eng:
        result = eng.analyze(SCHOLARS_MATE_FEN)
        assert result.best_move_san == "Qxf7#"
        assert result.mate_in == 1
        assert result.eval_score == "Mate in 1"
