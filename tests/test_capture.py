"""Unit tests for board region persistence and OpenCV board-to-FEN detection."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Set, Tuple

import chess
import cv2
import numpy as np
import pytest

from capture import BoardDetectionError, BoardRecognizer, BoardRegion


def _draw_synthetic_piece(tile: np.ndarray, symbol: str) -> None:
    """Draw a distinct geometric shape for each of the 6 piece types in white or black."""
    is_white = symbol.isupper()
    fill = (242, 242, 242) if is_white else (28, 28, 32)
    outline = (25, 25, 25) if is_white else (210, 210, 210)
    kind = symbol.lower()

    if kind == "p":
        cv2.circle(tile, (32, 22), 9, fill, -1)
        cv2.circle(tile, (32, 22), 9, outline, 2)
        pts = np.array([[22, 50], [42, 50], [37, 31], [27, 31]], np.int32)
        cv2.fillPoly(tile, [pts], fill)
        cv2.polylines(tile, [pts], True, outline, 2)
    elif kind == "r":
        cv2.rectangle(tile, (18, 16), (46, 26), fill, -1)
        cv2.rectangle(tile, (22, 26), (42, 46), fill, -1)
        cv2.rectangle(tile, (16, 46), (48, 54), fill, -1)
        cv2.rectangle(tile, (18, 16), (46, 26), outline, 2)
        cv2.rectangle(tile, (22, 26), (42, 46), outline, 2)
        cv2.rectangle(tile, (16, 46), (48, 54), outline, 2)
    elif kind == "n":
        pts = np.array(
            [[20, 52], [46, 52], [42, 34], [46, 20], [30, 14], [18, 26], [28, 30]],
            np.int32,
        )
        cv2.fillPoly(tile, [pts], fill)
        cv2.polylines(tile, [pts], True, outline, 2)
    elif kind == "b":
        pts = np.array([[32, 12], [43, 30], [38, 48], [26, 48], [21, 30]], np.int32)
        cv2.fillPoly(tile, [pts], fill)
        cv2.polylines(tile, [pts], True, outline, 2)
        cv2.line(tile, (28, 22), (36, 34), outline, 2)
    elif kind == "q":
        pts = np.array(
            [[16, 20], [24, 34], [32, 14], [40, 34], [48, 20], [44, 50], [20, 50]],
            np.int32,
        )
        cv2.fillPoly(tile, [pts], fill)
        cv2.polylines(tile, [pts], True, outline, 2)
    elif kind == "k":
        cv2.rectangle(tile, (29, 10), (35, 24), fill, -1)
        cv2.rectangle(tile, (24, 14), (40, 19), fill, -1)
        cv2.ellipse(tile, (32, 37), (15, 13), 0, 0, 360, fill, -1)
        cv2.ellipse(tile, (32, 37), (15, 13), 0, 0, 360, outline, 2)
        cv2.rectangle(tile, (29, 10), (35, 24), outline, 1)


def _render_synthetic_board(
    fen: str,
    white_bottom: bool = True,
    highlighted_squares: Set[Tuple[int, int]] | None = None,
) -> np.ndarray:
    """Render an 8x8 BGR board image (512x512) for a given FEN."""
    board = chess.Board(fen)
    tile_sz = 64
    img = np.zeros((tile_sz * 8, tile_sz * 8, 3), dtype=np.uint8)
    light_bgr = (210, 236, 238)
    dark_bgr = (86, 150, 118)
    highlight_bgr = (105, 235, 245)  # Yellow last-move highlight
    highlighted = highlighted_squares or set()

    for view_r in range(8):
        for view_c in range(8):
            board_r = view_r if white_bottom else 7 - view_r
            board_c = view_c if white_bottom else 7 - view_c
            sq = chess.square(board_c, 7 - board_r)

            bg = light_bgr if (board_r + board_c) % 2 == 0 else dark_bgr
            if (board_r, board_c) in highlighted:
                bg = highlight_bgr

            tile = np.full((tile_sz, tile_sz, 3), bg, dtype=np.uint8)
            piece = board.piece_at(sq)
            if piece is not None:
                _draw_synthetic_piece(tile, piece.symbol())

            y0, y1 = view_r * tile_sz, (view_r + 1) * tile_sz
            x0, x1 = view_c * tile_sz, (view_c + 1) * tile_sz
            img[y0:y1, x0:x1] = tile

    return img


def test_board_region_persistence(tmp_path: Path) -> None:
    cfg = tmp_path / "config.json"
    region = BoardRegion(left=100, top=120, width=640, height=640)
    region.save(cfg)

    loaded = BoardRegion.load(cfg)
    assert loaded == region
    assert loaded.to_mss_monitor() == {"left": 100, "top": 120, "width": 640, "height": 640}


def test_calibrate_and_recognize_starting_and_tactical_positions(tmp_path: Path) -> None:
    recognizer = BoardRecognizer(templates_dir=tmp_path / "templates")

    start_img = _render_synthetic_board(chess.STARTING_FEN, white_bottom=True)
    recognizer.calibrate_from_starting_board(start_img, white_bottom=True)
    assert recognizer.is_calibrated is True

    # Reload from disk to confirm persistence
    reloaded = BoardRecognizer(templates_dir=tmp_path / "templates")
    assert reloaded.is_calibrated is True

    # Verify White-bottom starting position
    detected_start = reloaded.image_to_fen(start_img, white_bottom=True)
    assert detected_start == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

    # Verify Black-bottom (flipped) starting position defaults turn to Black
    flipped_start_img = _render_synthetic_board(chess.STARTING_FEN, white_bottom=False)
    detected_flipped = reloaded.image_to_fen(flipped_start_img, white_bottom=False)
    assert detected_flipped == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"

    # Verify mid-game tactical position WITH yellow last-move highlights on both empty and occupied squares
    tactical_fen = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1"
    tactical_img = _render_synthetic_board(
        tactical_fen,
        white_bottom=True,
        highlighted_squares={(7, 3), (3, 7)},  # d1 (empty) -> h5 (White Queen)
    )
    detected_tactical = reloaded.image_to_fen(tactical_img, white_bottom=True, turn="w")
    assert detected_tactical == tactical_fen


def test_wood_grain_and_legal_move_dots_do_not_create_false_pieces(tmp_path: Path) -> None:
    """Empty squares with wood-grain color drift or legal-move dots must still classify as empty."""
    recognizer = BoardRecognizer(templates_dir=tmp_path / "templates")
    start_img = _render_synthetic_board(chess.STARTING_FEN, white_bottom=True)

    # Inject simulated horizontal wood-grain streaks across the board
    y_coords = np.arange(start_img.shape[0], dtype=np.float32)[:, None, None]
    grain = (18.0 * np.sin(y_coords * 0.35)).astype(np.int16)
    wood_start = np.clip(start_img.astype(np.int16) + grain, 0, 255).astype(np.uint8)

    recognizer.calibrate_from_starting_board(wood_start, white_bottom=True)

    # Render a mid-game board with wood grain AND Chess.com-style legal-move dots on empty squares
    fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 0 1"
    mid_img = _render_synthetic_board(fen, white_bottom=True)
    wood_mid = np.clip(mid_img.astype(np.int16) + grain, 0, 255).astype(np.uint8)
    # Draw subtle gray legal-move dots in the center of two empty squares (c3, d4)
    for row, col in ((5, 2), (4, 3)):
        cx = col * 64 + 32
        cy = row * 64 + 32
        cv2.circle(wood_mid, (cx, cy), 9, (90, 90, 90), -1)

    detected = recognizer.image_to_fen(wood_mid, white_bottom=True, turn="b")
    assert detected == fen


def test_calibrate_from_black_bottom_and_upside_down_guard(tmp_path: Path) -> None:
    """Calibration must auto-detect Black-at-bottom, and upside-down analysis must raise a clear error."""
    recognizer = BoardRecognizer(templates_dir=tmp_path / "templates")
    black_start_img = _render_synthetic_board(chess.STARTING_FEN, white_bottom=False)

    # Even if caller passes white_bottom=True mistakenly on a Black-at-bottom starting board,
    # auto-detection keeps White and Black templates right-side-up.
    recognizer.calibrate_from_starting_board(black_start_img, white_bottom=True)

    # Analyzing Black's perspective with white_bottom=False succeeds accurately
    black_mid_fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 0 1"
    black_mid_img = _render_synthetic_board(black_mid_fen, white_bottom=False)
    assert recognizer.image_to_fen(black_mid_img, white_bottom=False, turn="b") == black_mid_fen

    # Analyzing that same Black-bottom board while mistakenly set to white_bottom=True must fail
    # loudly instead of silently returning garbage upside-down moves!
    with pytest.raises(BoardDetectionError, match="upside-down"):
        recognizer.image_to_fen(black_mid_img, white_bottom=True, turn="b")


def test_grid_to_fen_validation_errors() -> None:
    # Missing kings
    empty_grid = [["" for _ in range(8)] for _ in range(8)]
    with pytest.raises(BoardDetectionError, match="White King"):
        BoardRecognizer.grid_to_fen(empty_grid)

    # Pawn on rank 8
    bad_pawn_grid = [["" for _ in range(8)] for _ in range(8)]
    bad_pawn_grid[0][0] = "P"
    bad_pawn_grid[0][4] = "k"
    bad_pawn_grid[7][4] = "K"
    with pytest.raises(BoardDetectionError, match="pawn on rank 1 or 8"):
        BoardRecognizer.grid_to_fen(bad_pawn_grid)
