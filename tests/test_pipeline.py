"""End-to-end integration test verifying the FEN -> Stockfish -> Gemini pipeline."""

from __future__ import annotations

from types import SimpleNamespace

import chess
import chess.engine
import pytest
from google.genai import errors

from engine import StockfishEngine, resolve_stockfish_path
from explainer import MoveExplainer


# Fried Liver / Italian tactical position where White's Ng5/d4 or Bxf7+ ideas shine;
# here White has an immediate forced mate-in-1 with Qxf7# for deterministic verification.
MATE_SAMPLE_FEN = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"

# Rich tactical middlegame position (Italian Game, White to move, multi-move PV)
MIDDLEGAME_SAMPLE_FEN = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 6 5"


class _FakePipelineGeminiClient:
    def __init__(self, rate_limit: bool = False) -> None:
        self.rate_limit = rate_limit
        self.last_prompt: str = ""
        self.last_model: str = ""
        self.models = self

    def generate_content(self, *, model: str, contents: str, config=None):
        self.last_model = model
        self.last_prompt = contents
        if self.rate_limit:
            raise errors.APIError(
                429,
                {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
            )
        return SimpleNamespace(
            text="This move seizes the initiative and improves piece activity along key central lines. "
            "It creates immediate tactical pressure while keeping White's king safe."
        )


def _make_engine_or_mock(sample_fen: str) -> tuple[StockfishEngine, bool]:
    """Use real Stockfish when available, falling back to a realistic mock otherwise."""
    try:
        binary = resolve_stockfish_path()
        return StockfishEngine(stockfish_path=binary, default_time_limit=0.3, default_depth=14), True
    except FileNotFoundError:
        eng = StockfishEngine()

        class _MockProc:
            def analyse(self, board: chess.Board, limit: chess.engine.Limit):
                if board.fen() == MATE_SAMPLE_FEN:
                    return {
                        "pv": [chess.Move.from_uci("h5f7")],
                        "score": chess.engine.PovScore(chess.engine.Mate(1), chess.WHITE),
                    }
                return {
                    "pv": [
                        chess.Move.from_uci("d2d3"),
                        chess.Move.from_uci("d7d6"),
                        chess.Move.from_uci("c1e3"),
                        chess.Move.from_uci("c5b6"),
                    ],
                    "score": chess.engine.PovScore(chess.engine.Cp(25), chess.WHITE),
                }

            def quit(self) -> None:
                pass

        eng._engine = _MockProc()  # type: ignore[assignment]
        return eng, False


def test_fen_to_stockfish_to_gemini_pipeline() -> None:
    engine, _is_live = _make_engine_or_mock(MIDDLEGAME_SAMPLE_FEN)
    gemini_client = _FakePipelineGeminiClient(rate_limit=False)
    explainer = MoveExplainer(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        client=gemini_client,
    )

    with engine:
        analysis = engine.analyze(MIDDLEGAME_SAMPLE_FEN, pv_length=4)
        explanation = explainer.explain(
            fen=analysis.fen,
            best_move_san=analysis.best_move_san,
            pv_san=analysis.pv_san,
        )

    assert analysis.best_move_san
    assert len(analysis.pv_san) >= 3
    assert analysis.eval_score
    assert explanation.status == "ok"
    assert gemini_client.last_model == "gemini-3.5-flash-lite"
    assert analysis.fen in gemini_client.last_prompt
    assert analysis.best_move_san in gemini_client.last_prompt
    assert analysis.pv_formatted in gemini_client.last_prompt


def test_pipeline_preserves_stockfish_output_on_gemini_429() -> None:
    engine, _is_live = _make_engine_or_mock(MATE_SAMPLE_FEN)
    gemini_client = _FakePipelineGeminiClient(rate_limit=True)
    explainer = MoveExplainer(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        client=gemini_client,
    )

    with engine:
        analysis = engine.analyze(MATE_SAMPLE_FEN)
        explanation = explainer.explain(
            fen=analysis.fen,
            best_move_san=analysis.best_move_san,
            pv_san=analysis.pv_san,
        )

    assert analysis.best_move_san == "Qxf7#"
    assert analysis.eval_score == "Mate in 1"
    assert explanation.status == "rate_limited"
    assert "429" in explanation.text
