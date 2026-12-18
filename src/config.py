from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENGINES_DIR = PROJECT_ROOT / "engines"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "artifacts" / "models"
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"

MAX_CPL_CAP = 500.0
OPENING_SKIP_PLIES = 8  # Skip first 4 full moves (8 plies) of opening theory
DEFAULT_ANALYSIS_TIME = 0.04  # seconds per ply for dataset generation
LIVE_ANALYSIS_TIME = 0.25  # seconds per position for live GUI suggestions


def find_stockfish_binary() -> Path:
    """Locate the Stockfish executable under engines/ or system PATH."""
    if ENGINES_DIR.exists():
        candidates = sorted(ENGINES_DIR.rglob("*stockfish*.exe"))
        if candidates:
            return candidates[0]
        any_exe = sorted(ENGINES_DIR.rglob("*.exe"))
        if any_exe:
            return any_exe[0]

    import shutil

    system_sf = shutil.which("stockfish")
    if system_sf:
        return Path(system_sf)

    raise FileNotFoundError(
        f"Stockfish binary not found in {ENGINES_DIR} or PATH. "
        "Download Stockfish into engines/stockfish/."
    )
