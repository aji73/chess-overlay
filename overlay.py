"""Compact, always-on-top PyQt6 desktop overlay for local Stockfish chess analysis."""

from __future__ import annotations

import logging
import sys
from typing import Literal, Optional

import chess
from PyQt6.QtCore import QObject, QPoint, QRectF, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QKeySequence, QPainter, QShortcut
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from capture import (
    BoardDetectionError,
    BoardRecognizer,
    BoardRegion,
    ScreenCapturer,
    create_region_selector,
)
from engine import EngineAnalysis, EngineError, StockfishEngine

logger = logging.getLogger(__name__)

UNICODE_PIECES = {
    "K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
    "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟",
}


class HotkeyBridge(QObject):
    """Listens for global Ctrl+Shift+A hotkey via pynput and forwards safely to Qt."""

    triggered = pyqtSignal()

    def __init__(self, hotkey: str = "<ctrl>+<shift>+a") -> None:
        super().__init__()
        self._hotkey = hotkey
        self._listener = None
        self.active = False

    def start(self) -> bool:
        try:
            from pynput import keyboard

            self._listener = keyboard.GlobalHotKeys({self._hotkey: self._on_hotkey})
            self._listener.daemon = True
            self._listener.start()
            self.active = True
            return True
        except Exception as exc:
            logger.warning("Global hotkey unavailable (%s): %s", self._hotkey, exc)
            self.active = False
            return False

    def _on_hotkey(self) -> None:
        self.triggered.emit()

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
            self.active = False


class MiniBoardWidget(QWidget):
    """Compact optional 8x8 preview of the detected FEN and recommended move squares."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._board: Optional[chess.Board] = None
        self._white_bottom: bool = True
        self._move_uci: Optional[str] = None
        self.setFixedSize(216, 216)

    def set_state(
        self, fen: str, white_bottom: bool, move_uci: Optional[str] = None
    ) -> None:
        try:
            self._board = chess.Board(fen)
        except ValueError:
            self._board = None
        self._white_bottom = white_bottom
        self._move_uci = move_uci
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        sq_size = self.width() / 8.0

        from_sq = None
        to_sq = None
        if self._move_uci and len(self._move_uci) >= 4:
            try:
                m = chess.Move.from_uci(self._move_uci)
                from_sq, to_sq = m.from_square, m.to_square
            except ValueError:
                pass

        light = QColor("#E2D2B8")
        dark = QColor("#A67C58")
        hl_from = QColor(250, 204, 21, 160)
        hl_to = QColor(74, 222, 128, 175)

        if sys.platform == "darwin":
            piece_font_family = "Apple Symbols"
        elif sys.platform == "win32":
            piece_font_family = "Segoe UI Symbol"
        else:
            piece_font_family = "DejaVu Sans"
        piece_font = QFont(piece_font_family, int(sq_size * 0.72))
        painter.setFont(piece_font)

        for vr in range(8):
            for vc in range(8):
                br = vr if self._white_bottom else 7 - vr
                bc = vc if self._white_bottom else 7 - vc
                sq = chess.square(bc, 7 - br)
                rect = QRectF(vc * sq_size, vr * sq_size, sq_size, sq_size)
                painter.fillRect(rect, light if (br + bc) % 2 == 0 else dark)

                if sq == from_sq:
                    painter.fillRect(rect, hl_from)
                elif sq == to_sq:
                    painter.fillRect(rect, hl_to)

                if self._board is not None:
                    piece = self._board.piece_at(sq)
                    if piece is not None:
                        glyph = UNICODE_PIECES[piece.symbol()]
                        painter.setPen(QColor("#FFFFFF") if piece.color else QColor("#111827"))
                        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, glyph)

        painter.end()


class AnalysisWorker(QThread):
    """Runs screen capture -> FEN -> Stockfish asynchronously (no external API calls)."""

    status_changed = pyqtSignal(str)
    engine_ready = pyqtSignal(object)  # EngineAnalysis
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        capturer: ScreenCapturer,
        recognizer: BoardRecognizer,
        engine: StockfishEngine,
        region: BoardRegion,
        white_bottom: bool,
        turn: Literal["w", "b"],
    ) -> None:
        super().__init__()
        self._capturer = capturer
        self._recognizer = recognizer
        self._engine = engine
        self._region = region
        self._white_bottom = white_bottom
        self._turn = turn

    def run(self) -> None:
        try:
            self.status_changed.emit("Capturing...")
            image = self._capturer.capture(self._region)

            self.status_changed.emit("Reading board...")
            fen = self._recognizer.image_to_fen(
                image,
                white_bottom=self._white_bottom,
                turn=self._turn,
            )

            self.status_changed.emit("Analyzing...")
            analysis = self._engine.analyze(fen)
            self.engine_ready.emit(analysis)
            side_label = "White" if self._turn == "w" else "Black"
            self.status_changed.emit(f"Ready • Best for {side_label}")
        except (BoardDetectionError, EngineError, FileNotFoundError) as exc:
            self.error_occurred.emit(str(exc))
        except Exception as exc:
            logger.exception("Unexpected error during analysis pipeline")
            self.error_occurred.emit(f"Unexpected error: {exc}")


class ChessOverlayWindow(QWidget):
    """Compact, always-on-top, semi-transparent Stockfish-only chess overlay."""

    def __init__(
        self,
        recognizer: BoardRecognizer,
        engine: StockfishEngine,
        capturer: Optional[ScreenCapturer] = None,
    ) -> None:
        super().__init__()
        self._recognizer = recognizer
        self._engine = engine
        self._capturer = capturer or ScreenCapturer()

        self._region: Optional[BoardRegion] = BoardRegion.load()
        self._white_bottom: bool = True
        self._analyze_opponent: bool = False
        self._last_analysis: Optional[EngineAnalysis] = None
        self._drag_pos: Optional[QPoint] = None
        self._selector = None
        self._worker: Optional[AnalysisWorker] = None

        self._setup_window()
        self._build_ui()
        self._apply_styles()
        self._setup_hotkeys()
        self._sync_side_buttons()
        self._refresh_region_status()

    @property
    def active_turn(self) -> Literal["w", "b"]:
        my_turn: Literal["w", "b"] = "w" if self._white_bottom else "b"
        if not self._analyze_opponent:
            return my_turn
        return "b" if my_turn == "w" else "w"

    def _setup_window(self) -> None:
        self.setWindowTitle("Stockfish Overlay")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(304 if sys.platform == "darwin" else 332)
        self.move(60, 80)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._card = QFrame()
        self._card.setObjectName("card")
        outer.addWidget(self._card)

        layout = QVBoxLayout(self._card)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(8)

        # Compact header bar (draggable)
        header = QHBoxLayout()
        header.setSpacing(6)

        title = QLabel("♟ Stockfish")
        title.setObjectName("title")
        header.addWidget(title)

        header.addStretch()

        self._min_btn = QPushButton("—")
        self._min_btn.setObjectName("iconBtn")
        self._min_btn.setFixedSize(22, 22)
        self._min_btn.setToolTip("Minimize")
        self._min_btn.clicked.connect(self.showMinimized)
        header.addWidget(self._min_btn)

        self._close_btn = QPushButton("×")
        self._close_btn.setObjectName("closeBtn")
        self._close_btn.setFixedSize(22, 22)
        self._close_btn.setToolTip("Close")
        self._close_btn.clicked.connect(self.close)
        header.addWidget(self._close_btn)

        layout.addLayout(header)

        # Compact result box: Best Move + From->To + Eval + PV
        result_box = QFrame()
        result_box.setObjectName("resultBox")
        result_layout = QVBoxLayout(result_box)
        result_layout.setContentsMargins(10, 8, 10, 8)
        result_layout.setSpacing(4)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        self._best_move_label = QLabel("—")
        self._best_move_label.setObjectName("bestMove")
        top_row.addWidget(self._best_move_label)

        self._squares_label = QLabel("")
        self._squares_label.setObjectName("squaresPill")
        self._squares_label.hide()
        top_row.addWidget(self._squares_label, alignment=Qt.AlignmentFlag.AlignVCenter)

        top_row.addStretch()

        self._eval_badge = QLabel("0.00")
        self._eval_badge.setObjectName("evalNeutral")
        self._eval_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top_row.addWidget(self._eval_badge, alignment=Qt.AlignmentFlag.AlignVCenter)
        result_layout.addLayout(top_row)

        self._pv_label = QLabel("Line: —")
        self._pv_label.setObjectName("pvLabel")
        self._pv_label.setWordWrap(True)
        result_layout.addWidget(self._pv_label)

        layout.addWidget(result_box)

        # Collapsible error banner (hidden during normal operation)
        self._error_label = QLabel("")
        self._error_label.setObjectName("errorBanner")
        self._error_label.setWordWrap(True)
        self._error_label.hide()
        layout.addWidget(self._error_label)

        # Unmistakable Playing Color row: Playing White | Playing Black | Opp turn
        side_row = QHBoxLayout()
        side_row.setSpacing(6)

        self._white_btn = QPushButton("♔ White")
        self._white_btn.setObjectName("sideBtn")
        self._white_btn.setCheckable(True)
        self._white_btn.setToolTip("You are playing White (White at bottom, White to move)")
        self._white_btn.clicked.connect(lambda: self.set_playing_color(white_bottom=True))
        side_row.addWidget(self._white_btn, stretch=2)

        self._black_btn = QPushButton("♚ Black")
        self._black_btn.setObjectName("sideBtn")
        self._black_btn.setCheckable(True)
        self._black_btn.setToolTip("You are playing Black (Black at bottom, Black to move)")
        self._black_btn.clicked.connect(lambda: self.set_playing_color(white_bottom=False))
        side_row.addWidget(self._black_btn, stretch=2)

        self._opp_btn = QPushButton("Opp")
        self._opp_btn.setObjectName("oppBtn")
        self._opp_btn.setCheckable(True)
        self._opp_btn.setToolTip("Toggle to calculate your opponent's best move without flipping the board")
        self._opp_btn.clicked.connect(self.toggle_opponent_turn)
        side_row.addWidget(self._opp_btn, stretch=1)

        layout.addLayout(side_row)

        # Compact action row
        action_row = QHBoxLayout()
        action_row.setSpacing(6)

        hotkey_label = "⌃⇧A" if sys.platform == "darwin" else "Ctrl+Shift+A"
        self._analyze_btn = QPushButton(f"Analyze ({hotkey_label})")
        self._analyze_btn.setObjectName("primaryBtn")
        self._analyze_btn.clicked.connect(self.trigger_analysis)
        action_row.addWidget(self._analyze_btn, stretch=3)

        self._select_btn = QPushButton("Region")
        self._select_btn.setObjectName("secondaryBtn")
        self._select_btn.setToolTip("Select the 8×8 chessboard area on your screen")
        self._select_btn.clicked.connect(self.select_board_region)
        action_row.addWidget(self._select_btn, stretch=1)

        self._calibrate_btn = QPushButton("Calibrate")
        self._calibrate_btn.setObjectName("secondaryBtn")
        self._calibrate_btn.setToolTip("Calibrate once from a fresh starting board (move 0)")
        self._calibrate_btn.clicked.connect(self.calibrate_board)
        action_row.addWidget(self._calibrate_btn, stretch=1)

        layout.addLayout(action_row)

        # Compact footer + collapsible mini board verification toggle
        footer_row = QHBoxLayout()
        footer_row.setSpacing(6)

        self._status_label = QLabel("Ready")
        self._status_label.setObjectName("statusLabel")
        footer_row.addWidget(self._status_label, stretch=1)

        self._preview_btn = QPushButton("Board ▾")
        self._preview_btn.setObjectName("linkBtn")
        self._preview_btn.setCheckable(True)
        self._preview_btn.setToolTip("Show/hide miniature view of the detected board")
        self._preview_btn.clicked.connect(self._toggle_board_preview)
        footer_row.addWidget(self._preview_btn)

        layout.addLayout(footer_row)

        self._mini_board = MiniBoardWidget()
        self._mini_board.hide()
        layout.addWidget(self._mini_board, alignment=Qt.AlignmentFlag.AlignHCenter)

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QFrame#card {
                background-color: rgba(17, 20, 27, 228);
                border: 1px solid rgba(255, 255, 255, 36);
                border-radius: 13px;
            }
            QLabel#title {
                color: #F8FAFC;
                font-size: 13px;
                font-weight: 700;
            }
            QPushButton#iconBtn, QPushButton#closeBtn {
                background: transparent;
                color: #94A3B8;
                border: none;
                border-radius: 5px;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton#iconBtn:hover {
                background-color: rgba(255, 255, 255, 24);
                color: #F8FAFC;
            }
            QPushButton#closeBtn:hover {
                background-color: rgba(239, 68, 68, 175);
                color: #FFFFFF;
            }
            QFrame#resultBox {
                background-color: rgba(30, 36, 48, 215);
                border: 1px solid rgba(255, 255, 255, 24);
                border-radius: 9px;
            }
            QLabel#bestMove {
                color: #4ADE80;
                font-size: 26px;
                font-weight: 800;
            }
            QLabel#squaresPill {
                background-color: rgba(255, 255, 255, 18);
                color: #E2E8F0;
                border: 1px solid rgba(255, 255, 255, 28);
                border-radius: 6px;
                padding: 2px 7px;
                font-size: 11.5px;
                font-family: Menlo, Monaco, Consolas, monospace;
                font-weight: 600;
            }
            QLabel#evalPositive {
                background-color: rgba(34, 197, 94, 48);
                color: #86EFAC;
                border: 1px solid rgba(74, 222, 128, 90);
                border-radius: 7px;
                padding: 4px 8px;
                font-size: 13px;
                font-weight: 700;
            }
            QLabel#evalNegative {
                background-color: rgba(239, 68, 68, 48);
                color: #FCA5A5;
                border: 1px solid rgba(248, 113, 113, 90);
                border-radius: 7px;
                padding: 4px 8px;
                font-size: 13px;
                font-weight: 700;
            }
            QLabel#evalNeutral {
                background-color: rgba(148, 163, 184, 38);
                color: #E2E8F0;
                border: 1px solid rgba(148, 163, 184, 75);
                border-radius: 7px;
                padding: 4px 8px;
                font-size: 13px;
                font-weight: 700;
            }
            QLabel#pvLabel {
                color: #CBD5E1;
                font-size: 11.5px;
                font-family: Menlo, Monaco, Consolas, monospace;
            }
            QLabel#errorBanner {
                background-color: rgba(120, 53, 15, 110);
                border: 1px solid rgba(251, 191, 36, 125);
                border-radius: 8px;
                padding: 7px 9px;
                color: #FDE68A;
                font-size: 11.5px;
            }
            QPushButton#primaryBtn {
                background-color: #22C55E;
                color: #052E16;
                border: none;
                border-radius: 7px;
                padding: 7px 8px;
                font-size: 12px;
                font-weight: 700;
            }
            QPushButton#primaryBtn:hover {
                background-color: #4ADE80;
            }
            QPushButton#primaryBtn:disabled {
                background-color: rgba(34, 197, 94, 90);
                color: rgba(5, 46, 22, 160);
            }
            QPushButton#secondaryBtn, QPushButton#sideBtn, QPushButton#oppBtn {
                background-color: rgba(51, 65, 85, 170);
                color: #CBD5E1;
                border: 1px solid rgba(255, 255, 255, 24);
                border-radius: 7px;
                padding: 6px 6px;
                font-size: 11.5px;
                font-weight: 600;
            }
            QPushButton#secondaryBtn:hover, QPushButton#sideBtn:hover, QPushButton#oppBtn:hover {
                background-color: rgba(71, 85, 105, 210);
                color: #FFFFFF;
            }
            QPushButton#sideBtn:checked {
                background-color: rgba(59, 130, 246, 145);
                border: 1px solid rgba(147, 197, 253, 165);
                color: #FFFFFF;
                font-weight: 700;
            }
            QPushButton#oppBtn:checked {
                background-color: rgba(245, 158, 11, 135);
                border: 1px solid rgba(253, 224, 71, 150);
                color: #FFFBEB;
            }
            QLabel#statusLabel {
                color: #94A3B8;
                font-size: 10.5px;
            }
            QPushButton#linkBtn {
                background: transparent;
                color: #93C5FD;
                border: none;
                font-size: 10.5px;
                font-weight: 600;
                padding: 0 2px;
            }
            QPushButton#linkBtn:hover {
                color: #BFDBFE;
            }
            """
        )

    def _setup_hotkeys(self) -> None:
        self._hotkey_bridge = HotkeyBridge("<ctrl>+<shift>+a")
        self._hotkey_bridge.triggered.connect(self.trigger_analysis)
        self._hotkey_bridge.start()

        local_shortcut = QShortcut(QKeySequence("Ctrl+Shift+A"), self)
        local_shortcut.activated.connect(self.trigger_analysis)

    def _sync_side_buttons(self) -> None:
        self._white_btn.setChecked(self._white_bottom)
        self._black_btn.setChecked(not self._white_bottom)
        self._opp_btn.setChecked(self._analyze_opponent)

    def _refresh_region_status(self) -> None:
        if self._region is None:
            self._status_label.setText("Click 'Region' to select board")
        else:
            cal = "calibrated" if self._recognizer.is_calibrated else "uncalibrated"
            self._status_label.setText(f"{self._region.width}×{self._region.height} • {cal}")

    def _show_error(self, message: str) -> None:
        self._error_label.setText(message)
        self._error_label.show()
        self.adjustSize()

    def _clear_error(self) -> None:
        if self._error_label.isVisible():
            self._error_label.hide()
            self.adjustSize()

    def _set_eval_badge(self, analysis: EngineAnalysis) -> None:
        self._eval_badge.setText(analysis.eval_score)
        # Color badge from the user's playing side perspective (+ is good for White, - is good for Black)
        sign = 1 if self._white_bottom else -1
        if analysis.mate_in is not None:
            style_name = "evalPositive" if (analysis.mate_in * sign) > 0 else "evalNegative"
        elif analysis.centipawns is not None:
            rel_cp = analysis.centipawns * sign
            if rel_cp >= 50:
                style_name = "evalPositive"
            elif rel_cp <= -50:
                style_name = "evalNegative"
            else:
                style_name = "evalNeutral"
        else:
            style_name = "evalNeutral"

        self._eval_badge.setObjectName(style_name)
        self._eval_badge.style().unpolish(self._eval_badge)
        self._eval_badge.style().polish(self._eval_badge)

    def _toggle_board_preview(self) -> None:
        show = self._preview_btn.isChecked()
        self._preview_btn.setText("Board ▴" if show else "Board ▾")
        self._mini_board.setVisible(show)
        self.adjustSize()

    # --- Mouse drag support for frameless overlay ---
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if event.buttons() == Qt.MouseButton.LeftButton and self._drag_pos is not None:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_pos = None

    # --- UI Actions ---
    def set_playing_color(self, white_bottom: bool) -> None:
        self._white_bottom = white_bottom
        self._analyze_opponent = False
        self._sync_side_buttons()
        self._clear_error()
        side = "White" if white_bottom else "Black"
        self._status_label.setText(f"Playing as {side} • Ready")
        if self._last_analysis is not None:
            self._set_eval_badge(self._last_analysis)
            self._mini_board.set_state(
                self._last_analysis.fen,
                self._white_bottom,
                self._last_analysis.best_move_uci,
            )

    def toggle_opponent_turn(self) -> None:
        self._analyze_opponent = self._opp_btn.isChecked()
        self._sync_side_buttons()
        target = "White" if self.active_turn == "w" else "Black"
        self._status_label.setText(f"Next analysis: {target} to move")

    def select_board_region(self) -> None:
        self.hide()
        QTimer.singleShot(120, self._open_region_selector)

    def _open_region_selector(self) -> None:
        self._selector = create_region_selector()
        self._selector.region_selected.connect(self._on_region_selected)
        self._selector.selection_cancelled.connect(self._on_selection_cancelled)
        self._selector.show()
        self._selector.raise_()
        self._selector.activateWindow()

    def _on_region_selected(self, region: BoardRegion) -> None:
        self._region = region
        region.save()
        self._selector = None
        self.show()
        self.raise_()
        self._clear_error()
        self._refresh_region_status()

    def _on_selection_cancelled(self) -> None:
        self._selector = None
        self.show()
        self.raise_()
        self._status_label.setText("Region selection cancelled")

    def calibrate_board(self) -> None:
        if self._region is None:
            self._show_error("Click 'Region' first to box your 8×8 chessboard.")
            return
        try:
            image = self._capturer.capture(self._region)
            # Pass white_bottom=None so calibration auto-detects White vs Black at bottom
            self._recognizer.calibrate_from_starting_board(image, white_bottom=None)
            self._clear_error()
            self._refresh_region_status()
            self._status_label.setText("Calibrated all 12 pieces • Ready")
        except BoardDetectionError as exc:
            self._status_label.setText("Calibration failed")
            self._show_error(str(exc))
        except Exception as exc:
            self._status_label.setText("Calibration error")
            self._show_error(f"Could not capture screen: {exc}")

    def trigger_analysis(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        if self._region is None:
            self._show_error("Click 'Region' first to select your chessboard.")
            return

        self._clear_error()
        self._analyze_btn.setEnabled(False)
        self._worker = AnalysisWorker(
            capturer=self._capturer,
            recognizer=self._recognizer,
            engine=self._engine,
            region=self._region,
            white_bottom=self._white_bottom,
            turn=self.active_turn,
        )
        self._worker.status_changed.connect(self._status_label.setText)
        self._worker.engine_ready.connect(self._on_engine_ready)
        self._worker.error_occurred.connect(self._on_error)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.start()

    def _on_engine_ready(self, analysis: EngineAnalysis) -> None:
        self._last_analysis = analysis
        self._clear_error()
        self._best_move_label.setText(analysis.best_move_san)
        self._squares_label.setText(analysis.move_squares)
        self._squares_label.show()
        self._set_eval_badge(analysis)
        self._pv_label.setText(f"Line: {analysis.pv_formatted}")
        self._mini_board.set_state(
            analysis.fen,
            self._white_bottom,
            analysis.best_move_uci,
        )

    def _on_error(self, message: str) -> None:
        self._status_label.setText("Analysis failed")
        self._show_error(message)

    def _on_worker_finished(self) -> None:
        self._analyze_btn.setEnabled(True)
        self._worker = None

    def closeEvent(self, event) -> None:  # noqa: N802
        self._hotkey_bridge.stop()
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(1500)
        self._engine.close()
        super().closeEvent(event)
