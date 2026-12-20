"""Screen capture, region selection, and local OpenCV board-to-FEN detection."""

from __future__ import annotations

import ctypes
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import chess
import chess.svg
import cv2
import mss
import numpy as np

from paths import get_user_data_dir

logger = logging.getLogger(__name__)

PIECE_SYMBOLS: Tuple[str, ...] = (
    "P", "N", "B", "R", "Q", "K",
    "p", "n", "b", "r", "q", "k",
)

STARTING_BOARD_GRID: Tuple[Tuple[str, ...], ...] = (
    ("r", "n", "b", "q", "k", "b", "n", "r"),
    ("p", "p", "p", "p", "p", "p", "p", "p"),
    ("", "", "", "", "", "", "", ""),
    ("", "", "", "", "", "", "", ""),
    ("", "", "", "", "", "", "", ""),
    ("", "", "", "", "", "", "", ""),
    ("P", "P", "P", "P", "P", "P", "P", "P"),
    ("R", "N", "B", "Q", "K", "B", "N", "R"),
)

DEFAULT_CONFIG_PATH = get_user_data_dir() / ".chess_overlay_config.json"
DEFAULT_TEMPLATES_DIR = get_user_data_dir() / "templates"


class BoardDetectionError(RuntimeError):
    """Raised when a captured board image cannot be converted into a valid FEN."""


@dataclass(frozen=True)
class BoardRegion:
    """Screen bounding box for the chessboard in logical screen coordinates."""

    left: int
    top: int
    width: int
    height: int

    def is_valid(self) -> bool:
        return self.width >= 64 and self.height >= 64

    def to_mss_monitor(self) -> Dict[str, int]:
        return {
            "left": int(self.left),
            "top": int(self.top),
            "width": int(self.width),
            "height": int(self.height),
        }

    def save(self, path: Path = DEFAULT_CONFIG_PATH) -> None:
        data: Dict[str, object] = {}
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                data = {}
        data["board_region"] = asdict(self)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG_PATH) -> Optional["BoardRegion"]:
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            reg = data.get("board_region")
            if not isinstance(reg, dict):
                return None
            region = cls(
                left=int(reg["left"]),
                top=int(reg["top"]),
                width=int(reg["width"]),
                height=int(reg["height"]),
            )
            return region if region.is_valid() else None
        except (KeyError, TypeError, ValueError, json.JSONDecodeError, OSError):
            return None


@dataclass
class PieceTemplate:
    """Normalized visual features for one chess piece symbol."""

    symbol: str
    fg_map: np.ndarray      # (48, 48) float32 filled silhouette [0, 1]
    edge_map: np.ndarray    # (48, 48) float32 contrast-clamped Sobel edge magnitude [0, 1]
    gray_map: np.ndarray    # (48, 48) float32 foreground-masked centered grayscale [-1, 1]
    mean_fg_luma: float     # 0..255 median interior brightness of the piece


class ScreenCapturer:
    """Captures a screen region using mss."""

    def capture(self, region: BoardRegion) -> np.ndarray:
        """Capture the selected screen region and return a BGR NumPy image."""
        if not region.is_valid():
            raise BoardDetectionError(
                f"Selected board region is too small ({region.width}x{region.height}). "
                "Please select the full 8x8 chessboard."
            )
        with mss.mss() as sct:
            raw = sct.grab(region.to_mss_monitor())
            bgra = np.asarray(raw, dtype=np.uint8)
            return bgra[:, :, :3].copy()


class BoardRecognizer:
    """Splits an 8x8 board screenshot into squares and classifies pieces into a FEN."""

    TILE_SIZE = 64
    INNER_SLICE = slice(8, 56)    # 48x48 template core
    SEARCH_SLICE = slice(6, 58)   # 52x52 candidate window (+-2px shift tolerance)
    TEMPLATE_FORMAT_VERSION = 2

    def __init__(self, templates_dir: Path = DEFAULT_TEMPLATES_DIR) -> None:
        self.templates_dir = Path(templates_dir)
        self.calibrated_path = self.templates_dir / "calibrated" / "piece_templates.npz"
        self.default_path = self.templates_dir / "default" / "piece_templates.npz"
        self.templates: Dict[str, PieceTemplate] = {}
        self.is_calibrated: bool = False
        self._luma_midpoint: Optional[float] = None
        self._luma_gap: float = 0.0
        self._load_best_available_templates()

    def _update_color_stats(self) -> None:
        if not self.templates:
            self._luma_midpoint = None
            self._luma_gap = 0.0
            return
        w_lumas = [t.mean_fg_luma for s, t in self.templates.items() if s.isupper()]
        b_lumas = [t.mean_fg_luma for s, t in self.templates.items() if s.islower()]
        if w_lumas and b_lumas:
            w_mean = float(np.mean(w_lumas))
            b_mean = float(np.mean(b_lumas))
            self._luma_midpoint = 0.5 * (w_mean + b_mean)
            self._luma_gap = w_mean - b_mean
        else:
            self._luma_midpoint = None
            self._luma_gap = 0.0

    def _load_best_available_templates(self) -> None:
        if self.calibrated_path.exists():
            try:
                loaded = self._load_templates_npz(self.calibrated_path)
                if loaded is not None:
                    self.templates = loaded
                    self.is_calibrated = True
                    self._update_color_stats()
                    return
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Failed to load calibrated templates: %s", exc)

        if self.default_path.exists():
            try:
                loaded = self._load_templates_npz(self.default_path)
                if loaded is not None:
                    self.templates = loaded
                    self.is_calibrated = False
                    self._update_color_stats()
                    return
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Failed to load default templates: %s", exc)

        try:
            self.templates = self._build_default_svg_templates()
            self._save_templates_npz(self.templates, self.default_path)
            self.is_calibrated = False
            self._update_color_stats()
        except Exception as exc:
            logger.info(
                "Default Qt SVG template rendering unavailable (%s); waiting for calibration.",
                exc,
            )
            self.templates = {}
            self.is_calibrated = False
            self._update_color_stats()

    @classmethod
    def _save_templates_npz(cls, templates: Dict[str, PieceTemplate], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, np.ndarray] = {
            "format_version": np.array([cls.TEMPLATE_FORMAT_VERSION], dtype=np.int32),
        }
        for sym, tmpl in templates.items():
            prefix = f"{'W' if sym.isupper() else 'B'}_{sym.upper()}"
            payload[f"{prefix}_fg"] = tmpl.fg_map.astype(np.float32)
            payload[f"{prefix}_edge"] = tmpl.edge_map.astype(np.float32)
            payload[f"{prefix}_gray"] = tmpl.gray_map.astype(np.float32)
            payload[f"{prefix}_luma"] = np.array([tmpl.mean_fg_luma], dtype=np.float32)
        np.savez_compressed(path, **payload)

    @classmethod
    def _load_templates_npz(cls, path: Path) -> Optional[Dict[str, PieceTemplate]]:
        templates: Dict[str, PieceTemplate] = {}
        with np.load(path) as data:
            version = int(data["format_version"][0]) if "format_version" in data else 1
            if version < cls.TEMPLATE_FORMAT_VERSION:
                logger.info(
                    "Ignoring older v%d template cache at %s; will regenerate/recalibrate.",
                    version,
                    path,
                )
                return None
            for sym in PIECE_SYMBOLS:
                prefix = f"{'W' if sym.isupper() else 'B'}_{sym.upper()}"
                templates[sym] = PieceTemplate(
                    symbol=sym,
                    fg_map=data[f"{prefix}_fg"].astype(np.float32),
                    edge_map=data[f"{prefix}_edge"].astype(np.float32),
                    gray_map=data[f"{prefix}_gray"].astype(np.float32),
                    mean_fg_luma=float(data[f"{prefix}_luma"][0]),
                )
        return templates

    def _build_default_svg_templates(self) -> Dict[str, PieceTemplate]:
        """Render standard Staunton piece SVGs from python-chess via PyQt6.QtSvg."""
        from PyQt6.QtCore import QByteArray
        from PyQt6.QtGui import QColor, QImage, QPainter
        from PyQt6.QtSvg import QSvgRenderer

        templates: Dict[str, PieceTemplate] = {}
        for sym in PIECE_SYMBOLS:
            svg_str = chess.svg.piece(chess.Piece.from_symbol(sym), size=self.TILE_SIZE)
            renderer = QSvgRenderer(QByteArray(svg_str.encode("utf-8")))
            if not renderer.isValid():
                raise RuntimeError(f"Invalid SVG for piece {sym}")

            image = QImage(self.TILE_SIZE, self.TILE_SIZE, QImage.Format.Format_RGBA8888)
            # Mid-gray neutral backdrop ensures crisp separation for both white and black pieces
            image.fill(QColor(128, 128, 128, 255))
            painter = QPainter(image)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            renderer.render(painter)
            painter.end()

            ptr = image.constBits()
            ptr.setsize(self.TILE_SIZE * self.TILE_SIZE * 4)
            rgba = np.frombuffer(ptr, dtype=np.uint8).reshape((self.TILE_SIZE, self.TILE_SIZE, 4))
            bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

            _, fg_full, edge_full, gray_full, luma = self._extract_tile_features(bgr)
            templates[sym] = PieceTemplate(
                symbol=sym,
                fg_map=fg_full[self.INNER_SLICE, self.INNER_SLICE].copy(),
                edge_map=edge_full[self.INNER_SLICE, self.INNER_SLICE].copy(),
                gray_map=gray_full[self.INNER_SLICE, self.INNER_SLICE].copy(),
                mean_fg_luma=luma,
            )
        return templates

    @classmethod
    def split_board_tiles(cls, image_bgr: np.ndarray) -> List[List[np.ndarray]]:
        """Split a board image into an 8x8 list of resized BGR tiles."""
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] < 3:
            raise BoardDetectionError("Captured image is empty or invalid.")
        h, w = image_bgr.shape[:2]
        if h < 64 or w < 64:
            raise BoardDetectionError(f"Captured board image is too small ({w}x{h}).")

        tiles: List[List[np.ndarray]] = []
        for r in range(8):
            y0 = int(round(r * h / 8.0))
            y1 = int(round((r + 1) * h / 8.0))
            row_tiles: List[np.ndarray] = []
            for c in range(8):
                x0 = int(round(c * w / 8.0))
                x1 = int(round((c + 1) * w / 8.0))
                crop = image_bgr[y0:y1, x0:x1, :3]
                tile = cv2.resize(crop, (cls.TILE_SIZE, cls.TILE_SIZE), interpolation=cv2.INTER_AREA)
                row_tiles.append(tile)
            tiles.append(row_tiles)
        return tiles

    @classmethod
    def _extract_tile_features(
        cls, tile_bgr: np.ndarray
    ) -> Tuple[bool, np.ndarray, np.ndarray, np.ndarray, float]:
        """Compute background-invariant occupancy, silhouette, clamped edges, masked gray, and luma."""
        # Use perceptual CIELAB distance from the 4-corner median background color.
        # This adapts to light/dark wood, yellow last-move highlights, and red check highlights,
        # while cleanly separating neutral white pieces from warm/yellow backgrounds.
        tile_lab = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        corners = np.concatenate(
            [
                tile_lab[2:8, 2:8].reshape(-1, 3),
                tile_lab[2:8, 56:62].reshape(-1, 3),
                tile_lab[56:62, 2:8].reshape(-1, 3),
                tile_lab[56:62, 56:62].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_lab = np.median(corners, axis=0)
        corner_spread = float(np.percentile(np.linalg.norm(corners - bg_lab, axis=1), 95))
        fg_thresh = max(28.0, 2.2 * corner_spread + 10.0)
        fg_dist = np.linalg.norm(tile_lab - bg_lab, axis=2)

        gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(gx, gy)

        # Evaluate occupancy in the inner center region (avoids grid lines and corner labels).
        inner_dist = fg_dist[10:54, 10:54]
        inner_grad = grad_mag[10:54, 10:54]

        fg_pixel_ratio = float(np.mean(inner_dist > fg_thresh))
        strong_edge_ratio = float(np.mean(inner_grad > 58.0))
        is_occupied = (strong_edge_ratio >= 0.040) or (
            fg_pixel_ratio >= 0.12 and strong_edge_ratio >= 0.018
        )

        # Build a filled piece silhouette from adaptive perceptual color distance + edges.
        # Keeping edges intact before closing ensures thin outlines stay closed for contour fill.
        raw_mask = ((fg_dist > fg_thresh) | (grad_mag > 52.0)).astype(np.uint8) * 255
        raw_mask[:6, :] = 0
        raw_mask[-6:, :] = 0
        raw_mask[:, :6] = 0
        raw_mask[:, -6:] = 0

        kernel3 = np.ones((3, 3), dtype=np.uint8)
        closed_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel3, iterations=1)
        contours, _ = cv2.findContours(closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled_mask = np.zeros_like(closed_mask)
        significant = [cnt for cnt in contours if cv2.contourArea(cnt) >= 60.0]
        if significant:
            cv2.drawContours(filled_mask, significant, -1, 255, thickness=cv2.FILLED)

        fg_norm = filled_mask.astype(np.float32) / 255.0

        # Contrast-clamped edge map: edges >= 115 saturate uniformly to 1.0 so a piece calibrated
        # on a light square (e.g. White Queen on d1) has the exact same edge signature when it
        # moves to a dark square, yellow highlight, or red check square.
        edge_norm = np.clip(grad_mag / 115.0, 0.0, 1.0).astype(np.float32)

        # Background-masked centered grayscale [-1, 1]:
        # Inside silhouette: bright white pieces are positive (+0.4..+0.9), dark black pieces are
        # negative (-0.9..-0.4). Outside silhouette: 0.0 (square-color invariant!).
        centered_gray = (gray - 128.0) / 128.0
        gray_norm = np.where(filled_mask > 0, centered_gray, 0.0).astype(np.float32)

        # Erode the filled silhouette slightly to strip dark outlines around white pieces
        # (and light outlines around black pieces), isolating true interior piece brightness.
        interior_mask = cv2.erode(filled_mask, kernel3, iterations=2)
        if np.count_nonzero(interior_mask[cls.INNER_SLICE, cls.INNER_SLICE]) < 20:
            interior_mask = cv2.erode(filled_mask, kernel3, iterations=1)
        if np.count_nonzero(interior_mask[cls.INNER_SLICE, cls.INNER_SLICE]) < 10:
            interior_mask = filled_mask

        inner_gray = gray[cls.INNER_SLICE, cls.INNER_SLICE]
        inner_interior = interior_mask[cls.INNER_SLICE, cls.INNER_SLICE] > 0
        if np.any(inner_interior):
            mean_fg_luma = float(np.median(inner_gray[inner_interior]))
        else:
            mean_fg_luma = float(np.median(inner_gray))

        return is_occupied, fg_norm, edge_norm, gray_norm, mean_fg_luma

    def calibrate_from_starting_board(
        self, image_bgr: np.ndarray, white_bottom: Optional[bool] = None
    ) -> Dict[str, PieceTemplate]:
        """Extract and persist exact piece templates from a standard starting chessboard screenshot.

        If `white_bottom` is None (or even if passed explicitly), automatically verifies which
        side's pieces are brighter so calibrating while playing Black never swaps White/Black.
        """
        raw_tiles = self.split_board_tiles(image_bgr)

        # Measure interior piece brightness on top two ranks vs bottom two ranks to auto-verify
        # which color is at the bottom of the starting board.
        top_lumas: List[float] = []
        bot_lumas: List[float] = []
        for r in (0, 1):
            for c in range(8):
                occ, _, _, _, lu = self._extract_tile_features(raw_tiles[r][c])
                if occ:
                    top_lumas.append(lu)
        for r in (6, 7):
            for c in range(8):
                occ, _, _, _, lu = self._extract_tile_features(raw_tiles[r][c])
                if occ:
                    bot_lumas.append(lu)

        if len(top_lumas) < 12 or len(bot_lumas) < 12:
            raise BoardDetectionError(
                "Starting board pieces were not all visible. Open a fresh game (move 0) "
                "inside the selected region before calibrating."
            )

        detected_white_bottom = float(np.median(bot_lumas)) >= float(np.median(top_lumas))
        use_white_bottom = detected_white_bottom if white_bottom is None else white_bottom
        if white_bottom is not None and white_bottom != detected_white_bottom:
            logger.info(
                "Auto-corrected calibration orientation: detected %s at bottom.",
                "White" if detected_white_bottom else "Black",
            )
            use_white_bottom = detected_white_bottom

        tiles = (
            raw_tiles
            if use_white_bottom
            else [list(reversed(row)) for row in reversed(raw_tiles)]
        )

        accum_fg: Dict[str, List[np.ndarray]] = {sym: [] for sym in PIECE_SYMBOLS}
        accum_edge: Dict[str, List[np.ndarray]] = {sym: [] for sym in PIECE_SYMBOLS}
        accum_gray: Dict[str, List[np.ndarray]] = {sym: [] for sym in PIECE_SYMBOLS}
        accum_luma: Dict[str, List[float]] = {sym: [] for sym in PIECE_SYMBOLS}

        for r in range(8):
            for c in range(8):
                sym = STARTING_BOARD_GRID[r][c]
                if not sym:
                    continue
                is_occ, fg_norm, edge_norm, gray_norm, luma = self._extract_tile_features(tiles[r][c])
                if not is_occ:
                    sq_name = chess.square_name(chess.square(c, 7 - r))
                    raise BoardDetectionError(
                        f"Expected piece '{sym}' at starting square {sq_name} appeared empty. "
                        "Ensure the full starting position (before move 1) is visible inside the region."
                    )
                accum_fg[sym].append(fg_norm[self.INNER_SLICE, self.INNER_SLICE])
                accum_edge[sym].append(edge_norm[self.INNER_SLICE, self.INNER_SLICE])
                accum_gray[sym].append(gray_norm[self.INNER_SLICE, self.INNER_SLICE])
                accum_luma[sym].append(luma)

        calibrated: Dict[str, PieceTemplate] = {}
        for sym in PIECE_SYMBOLS:
            calibrated[sym] = PieceTemplate(
                symbol=sym,
                fg_map=np.mean(accum_fg[sym], axis=0).astype(np.float32),
                edge_map=np.mean(accum_edge[sym], axis=0).astype(np.float32),
                gray_map=np.mean(accum_gray[sym], axis=0).astype(np.float32),
                mean_fg_luma=float(np.mean(accum_luma[sym])),
            )

        self.templates = calibrated
        self.is_calibrated = True
        self._update_color_stats()
        self._save_templates_npz(calibrated, self.calibrated_path)
        return calibrated

    @staticmethod
    def _safe_match_score(candidate_window: np.ndarray, template: np.ndarray) -> float:
        if float(np.std(candidate_window)) < 1e-5 or float(np.std(template)) < 1e-5:
            return 0.0
        res = cv2.matchTemplate(candidate_window, template, cv2.TM_CCOEFF_NORMED)
        score = float(np.max(res))
        return 0.0 if np.isnan(score) or np.isinf(score) else score

    def classify_tile(self, tile_bgr: np.ndarray) -> str:
        """Classify a single 64x64 BGR square tile into '' or a piece symbol (P..k)."""
        if not self.templates:
            raise BoardDetectionError(
                "No piece templates are loaded. Click 'Calibrate' on a starting position first."
            )

        is_occupied, fg_norm, edge_norm, gray_norm, luma = self._extract_tile_features(tile_bgr)
        if not is_occupied:
            return ""

        fg_window = fg_norm[self.SEARCH_SLICE, self.SEARCH_SLICE]
        edge_window = edge_norm[self.SEARCH_SLICE, self.SEARCH_SLICE]
        gray_window = gray_norm[self.SEARCH_SLICE, self.SEARCH_SLICE]

        best_symbol = ""
        best_score = -1e9
        best_edge_corr = -1e9
        best_visual_match = -1e9

        use_polarity_guard = self._luma_midpoint is not None and self._luma_gap >= 50.0
        luma_mid = self._luma_midpoint if self._luma_midpoint is not None else 128.0

        for sym, tmpl in self.templates.items():
            edge_corr = self._safe_match_score(edge_window, tmpl.edge_map)
            gray_corr = self._safe_match_score(gray_window, tmpl.gray_map)
            shape_corr = self._safe_match_score(fg_window, tmpl.fg_map)
            luma_sim = 1.0 - min(abs(luma - tmpl.mean_fg_luma) / 180.0, 1.0)

            visual_match = 0.55 * edge_corr + 0.30 * max(gray_corr, 0.0) + 0.15 * shape_corr
            score = 0.45 * edge_corr + 0.30 * gray_corr + 0.15 * shape_corr + 0.10 * luma_sim

            # Prevent color flips (White <-> Black) when interior brightness clearly indicates color
            if use_polarity_guard:
                if luma > luma_mid + 18.0 and sym.islower():
                    score -= 0.35
                elif luma < luma_mid - 18.0 and sym.isupper():
                    score -= 0.35

            if score > best_score:
                best_score = score
                best_symbol = sym
                best_edge_corr = edge_corr
                best_visual_match = visual_match

        # Reject empty textured/highlighted squares or legal-move dots that don't actually match
        # any chess piece's edges or masked appearance.
        min_edge = 0.28 if self.is_calibrated else 0.22
        min_visual = 0.36 if self.is_calibrated else 0.30
        if best_visual_match < min_visual or best_edge_corr < min_edge:
            return ""

        return best_symbol

    @staticmethod
    def looks_upside_down(grid: List[List[str]]) -> bool:
        """Detect strongly upside-down boards (e.g. playing Black while set to White)."""
        white_high_pawns = sum(1 for r in (1, 2) for c in range(8) if grid[r][c] == "P")
        white_low_pawns = sum(1 for r in (5, 6) for c in range(8) if grid[r][c] == "P")
        black_low_pawns = sum(1 for r in (5, 6) for c in range(8) if grid[r][c] == "p")
        black_high_pawns = sum(1 for r in (1, 2) for c in range(8) if grid[r][c] == "p")

        if white_high_pawns >= 3 and black_low_pawns >= 3 and white_low_pawns == 0 and black_high_pawns == 0:
            return True

        w_king_top = any(grid[0][c] == "K" for c in range(8))
        b_king_bot = any(grid[7][c] == "k" for c in range(8))
        if w_king_top and b_king_bot and white_high_pawns >= 2 and black_low_pawns >= 2:
            return True

        return False

    def image_to_grid(self, image_bgr: np.ndarray, white_bottom: bool = True) -> List[List[str]]:
        """Convert a board image into an 8x8 canonical grid (row 0 = rank 8, col 0 = file a)."""
        tiles = self.split_board_tiles(image_bgr)
        if not white_bottom:
            tiles = [list(reversed(row)) for row in reversed(tiles)]

        return [[self.classify_tile(tiles[r][c]) for c in range(8)] for r in range(8)]

    @staticmethod
    def grid_to_fen(
        grid: List[List[str]],
        turn: Literal["w", "b"] = "w",
        validate: bool = True,
    ) -> str:
        """Convert an 8x8 canonical piece grid into a validated FEN string."""
        if len(grid) != 8 or any(len(row) != 8 for row in grid):
            raise BoardDetectionError("Board grid must be 8x8.")

        fen_ranks: List[str] = []
        white_kings = 0
        black_kings = 0
        for r, row in enumerate(grid):
            empty_run = 0
            parts: List[str] = []
            for sym in row:
                if not sym:
                    empty_run += 1
                else:
                    if sym == "K":
                        white_kings += 1
                    elif sym == "k":
                        black_kings += 1
                    if r in (0, 7) and sym in ("P", "p"):
                        raise BoardDetectionError(
                            "Detected a pawn on rank 1 or 8. Check White/Black orientation or recalibrate."
                        )
                    if empty_run:
                        parts.append(str(empty_run))
                        empty_run = 0
                    parts.append(sym)
            if empty_run:
                parts.append(str(empty_run))
            fen_ranks.append("".join(parts))

        if validate:
            if white_kings != 1 or black_kings != 1:
                raise BoardDetectionError(
                    f"Expected 1 White King and 1 Black King, found {white_kings}W / {black_kings}B. "
                    "Recalibrate on a starting board or re-select the board region."
                )
            if BoardRecognizer.looks_upside_down(grid):
                raise BoardDetectionError(
                    "Board appears upside-down! Switch between Playing White and Playing Black."
                )

        # Optimistic castling rights from pieces on home squares
        castling = ""
        if grid[7][4] == "K":
            if grid[7][7] == "R":
                castling += "K"
            if grid[7][0] == "R":
                castling += "Q"
        if grid[0][4] == "k":
            if grid[0][7] == "r":
                castling += "k"
            if grid[0][0] == "r":
                castling += "q"
        if not castling:
            castling = "-"

        fen = f"{'/'.join(fen_ranks)} {turn} {castling} - 0 1"

        if validate:
            try:
                board = chess.Board(fen)
            except ValueError as exc:
                raise BoardDetectionError(f"Generated invalid FEN ({fen}): {exc}") from exc

            status = board.status()
            if status & chess.STATUS_OPPOSITE_CHECK:
                other = "Black" if turn == "w" else "White"
                raise BoardDetectionError(
                    f"Detected position has {other} in check while it is not their turn. "
                    "Check Playing White/Black or Turn toggle."
                )

        return fen

    def image_to_fen(
        self,
        image_bgr: np.ndarray,
        white_bottom: bool = True,
        turn: Optional[Literal["w", "b"]] = None,
        validate: bool = True,
    ) -> str:
        """Detect pieces from a board screenshot and return a valid FEN string."""
        active_turn: Literal["w", "b"] = turn if turn is not None else ("w" if white_bottom else "b")
        grid = self.image_to_grid(image_bgr, white_bottom=white_bottom)
        return self.grid_to_fen(grid, turn=active_turn, validate=validate)


def _get_win32_cursor_pos() -> Optional[Tuple[int, int]]:
    """Return physical screen cursor coordinates (x, y) on Windows for DPI-accurate mss capture."""
    if sys.platform != "win32":
        return None
    try:
        class _POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        pt = _POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return int(pt.x), int(pt.y)
    except Exception:
        pass
    return None


def create_region_selector():
    """Lazily construct a PyQt6 full-screen click-and-drag region selector widget."""
    from PyQt6.QtCore import QPoint, QRect, Qt, pyqtSignal
    from PyQt6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen
    from PyQt6.QtWidgets import QWidget

    class RegionSelector(QWidget):
        """Translucent fullscreen overlay allowing click-and-drag chessboard selection."""

        region_selected = pyqtSignal(object)  # Emits BoardRegion
        selection_cancelled = pyqtSignal()

        def __init__(self) -> None:
            super().__init__()
            self._origin: Optional[QPoint] = None
            self._current: Optional[QPoint] = None
            self._origin_phys: Optional[Tuple[int, int]] = None
            self._virtual_rect = QGuiApplication.primaryScreen().virtualGeometry()

            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.setGeometry(self._virtual_rect)

        def keyPressEvent(self, event) -> None:  # noqa: N802
            if event.key() == Qt.Key.Key_Escape:
                self.selection_cancelled.emit()
                self.close()
            else:
                super().keyPressEvent(event)

        def mousePressEvent(self, event) -> None:  # noqa: N802
            if event.button() == Qt.MouseButton.LeftButton:
                self._origin = event.pos()
                self._current = event.pos()
                self._origin_phys = _get_win32_cursor_pos()
                self.update()

        def mouseMoveEvent(self, event) -> None:  # noqa: N802
            if self._origin is not None:
                self._current = event.pos()
                self.update()

        def mouseReleaseEvent(self, event) -> None:  # noqa: N802
            if event.button() == Qt.MouseButton.LeftButton and self._origin is not None:
                end_pos = event.pos()
                end_phys = _get_win32_cursor_pos()
                if self._origin_phys is not None and end_phys is not None:
                    x1, y1 = self._origin_phys
                    x2, y2 = end_phys
                    region = BoardRegion(
                        left=min(x1, x2),
                        top=min(y1, y2),
                        width=abs(x2 - x1),
                        height=abs(y2 - y1),
                    )
                else:
                    rect = QRect(self._origin, end_pos).normalized()
                    global_top_left = self.mapToGlobal(rect.topLeft())
                    region = BoardRegion(
                        left=int(global_top_left.x()),
                        top=int(global_top_left.y()),
                        width=int(rect.width()),
                        height=int(rect.height()),
                    )
                self._origin = None
                self._current = None
                self._origin_phys = None
                self.close()
                if region.is_valid():
                    self.region_selected.emit(region)
                else:
                    self.selection_cancelled.emit()

        def paintEvent(self, event) -> None:  # noqa: N802
            painter = QPainter(self)
            painter.fillRect(self.rect(), QColor(0, 0, 0, 110))

            ui_font = "Segoe UI" if sys.platform == "win32" else "Helvetica Neue"
            mono_font = "Consolas" if sys.platform == "win32" else "Menlo"

            painter.setPen(QColor(255, 255, 255))
            painter.setFont(QFont(ui_font, 14, QFont.Weight.DemiBold))
            banner = "Click and drag around the 8×8 chessboard  •  Press Esc to cancel"
            painter.drawText(
                self.rect().adjusted(0, 28, 0, 0),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                banner,
            )

            if self._origin is not None and self._current is not None:
                sel = QRect(self._origin, self._current).normalized()
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
                painter.fillRect(sel, Qt.GlobalColor.transparent)
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

                painter.setPen(QPen(QColor(74, 222, 128), 2))
                painter.drawRect(sel)

                grid_pen = QPen(QColor(74, 222, 128, 95), 1, Qt.PenStyle.DashLine)
                painter.setPen(grid_pen)
                for i in range(1, 8):
                    x = sel.left() + int(round(i * sel.width() / 8.0))
                    y = sel.top() + int(round(i * sel.height() / 8.0))
                    painter.drawLine(x, sel.top(), x, sel.bottom())
                    painter.drawLine(sel.left(), y, sel.right(), y)

                dim_text = f"{sel.width()} × {sel.height()} px"
                painter.setPen(QColor(255, 255, 255))
                painter.setFont(QFont(mono_font, 11, QFont.Weight.Bold))
                painter.drawText(sel.left() + 6, max(20, sel.top() - 8), dim_text)

            painter.end()

    return RegionSelector()
