# Stockfish Chess Overlay

A compact, semi-transparent, always-on-top desktop overlay that reads any on-screen chessboard locally using OpenCV and displays the best move, evaluation score, and principal variation from **Stockfish** — completely offline with no API keys required.

Works on **Windows** (standalone `.exe` with Stockfish bundled) and **macOS**.

---

## Features

- **100% Local & Offline:** Screen capture (`mss`), OpenCV piece recognition, and local Stockfish UCI evaluation run entirely on your machine.
- **Standalone Windows `.exe`:** Download and double-click — Python and Stockfish are bundled inside.
- **DPI-Aware Region Selector:** Drag a box around any 8×8 chessboard (supports Windows 125%–200% scaling and multi-monitor setups).
- **One-Click Calibration:** Calibrate once on a fresh starting board (move 0) to match any chess site's piece theme and board colors.
- **Playing Side & Opponent Toggle:** Switch between **White**, **Black**, or **Opp** (analyze your opponent's best reply without flipping the board).
- **Global Hotkey:** Press `Ctrl+Shift+A` (`⌃⇧A` on macOS) anytime to analyze the current position.
- **Mini Board Preview:** Expandable 8×8 board view to verify detected pieces and highlighted move squares.

---

## Quick Start (Windows — Recommended)

1. Go to the [**Releases**](../../releases) page (or the latest **Actions → Build Windows Executable** artifact).
2. Download **`StockfishOverlay.exe`**.
3. Double-click **`StockfishOverlay.exe`** to launch.
   - *(If Windows SmartScreen warns about an unrecognized app, click **More info → Run anyway**.)*

No Python installation or separate Stockfish download is required. Your saved board region and calibrated piece templates are stored automatically in `%APPDATA%\StockfishOverlay`.

---

## Quick Start (macOS / Running from Source)

### Prerequisites
- Python 3.10+
- Stockfish:
  - **macOS:** `brew install stockfish`
  - **Windows:** Download from [stockfishchess.org](https://stockfishchess.org/download/) and place `stockfish.exe` in `./bin/stockfish.exe` (or set `STOCKFISH_PATH` in `.env`).

### Install & Run
```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

### CLI Mode (Analyze a FEN directly)
```bash
python main.py --fen "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
```

---

## How to Use

1. **Select Region:** Click **Region** and drag a tight box around the 8×8 chessboard (excluding rank/file labels outside the board if possible).
2. **Calibrate (once per piece theme):** Open a fresh starting position (move 0) and click **Calibrate**. The app automatically detects whether White or Black is at the bottom.
3. **Choose Your Side:** Click **White** or **Black** to match the side you are playing.
4. **Analyze:** Click **Analyze** or press `Ctrl+Shift+A` (`⌃⇧A` on macOS).
   - Toggle **Opp** if you want Stockfish to calculate your opponent's best move.
   - Click **Board ▾** to verify the detected board and see the suggested move highlighted.

---

## Building the Windows `.exe` Locally

On a Windows machine with Python 3.12+ installed:

```powershell
pip install -r requirements.txt pyinstaller
.\scripts\build_windows.ps1
```

This automatically downloads the official Stockfish Windows binary into `bin\stockfish.exe` and builds a single-file `dist\StockfishOverlay.exe`.

---

## Running Tests

```bash
pytest
```

---

## Disclaimer

This tool is intended for **post-game analysis, study, puzzles, and offline practice**. Do not use engine assistance during rated or fair-play-monitored online games — doing so violates the Terms of Service of online chess platforms.

---

## License

MIT — see [LICENSE](LICENSE).
