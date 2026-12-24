from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import chess.pgn
import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import GroupShuffleSplit

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
from src.engine.stockfish_analyzer import StockfishAnalyzer
from src.features.extractor import FEATURE_COLUMNS, extract_player_features
from src.models.train import _compute_threshold_analysis


def find_tos_accounts_from_raw(max_users_to_check: int = 400) -> list[str]:
    """Scan usernames in raw Lichess PGNs via Lichess bulk API for tosViolation accounts."""
    raw_pgn = RAW_DATA_DIR / "lichess_human_games.pgn"
    if not raw_pgn.exists():
        return []

    text = raw_pgn.read_text(encoding="utf-8", errors="ignore")
    names = set(re.findall(r'\[(?:White|Black)\s+"([^"]+)"\]', text))
    candidates = [n for n in sorted(names) if n and n != "?" and not n.startswith("BOT ")][:max_users_to_check]

    tos_users: list[str] = []
    for i in range(0, len(candidates), 200):
        batch = candidates[i : i + 200]
        try:
            resp = requests.post(
                "https://lichess.org/api/users",
                data=",".join(batch),
                headers={"Content-Type": "text/plain"},
                timeout=15,
            )
            if resp.status_code != 200:
                continue
            for user in resp.json():
                if user.get("tosViolation"):
                    tos_users.append(str(user.get("username") or user.get("id")))
        except Exception:
            continue
    return tos_users


def evaluate_external_tos_games(max_games: int = 24) -> dict[str, Any]:
    """Evaluate saved XGBoost & Ensemble on real Lichess tosViolation accounts if available."""
    tos_users = find_tos_accounts_from_raw(max_users_to_check=500)
    if not tos_users:
        return {
            "available": False,
            "checked_users": 500,
            "tos_accounts_found": 0,
            "note": "No tosViolation accounts found in current raw sample.",
        }

    xgb_pipe = joblib.load(MODELS_DIR / "xgboost.joblib")
    collected_pgns: list[tuple[str, str, str]] = []  # (user, color, pgn)

    for uname in tos_users[:10]:
        if len(collected_pgns) >= max_games:
            break
        try:
            resp = requests.get(
                f"https://lichess.org/api/games/user/{uname}",
                params={"max": "6", "rated": "true", "perfType": "blitz,rapid,classical"},
                headers={"Accept": "application/x-chess-pgn"},
                timeout=20,
            )
            if resp.status_code != 200:
                continue
            pgn_io = io.StringIO(resp.text)
            while len(collected_pgns) < max_games:
                g = chess.pgn.read_game(pgn_io)
                if g is None:
                    break
                if sum(1 for _ in g.mainline_moves()) < 40:
                    continue
                w = g.headers.get("White", "").lower()
                color = "white" if w == uname.lower() else "black"
                exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
                collected_pgns.append((uname, color, g.accept(exporter)))
        except Exception:
            continue

    if not collected_pgns:
        return {
            "available": False,
            "tos_accounts_found": len(tos_users),
            "games_evaluated": 0,
            "note": "Found tosViolation accounts but no >=20-move rated games exported.",
        }

    probs: list[float] = []
    acpls: list[float] = []
    with StockfishAnalyzer(threads=2, hash_mb=64) as sf:
        for uname, color, pgn_txt in collected_pgns:
            try:
                analysis = sf.analyze_pgn(pgn_txt, time_per_ply=0.035, depth=9, max_plies=110)
                feats = extract_player_features(analysis, color=color)
                row = pd.DataFrame([{col: feats[col] for col in FEATURE_COLUMNS}])
                prob = float(xgb_pipe.predict_proba(row)[0, 1])
                probs.append(prob)
                acpls.append(float(feats["acpl"]))
            except Exception:
                continue

    if not probs:
        return {"available": False, "tos_accounts_found": len(tos_users), "games_evaluated": 0}

    flagged_50 = sum(1 for p in probs if p >= 0.5)
    flagged_75 = sum(1 for p in probs if p >= 0.75)
    return {
        "available": True,
        "tos_accounts_found": len(tos_users),
        "sample_accounts": tos_users[:5],
        "games_evaluated": len(probs),
        "mean_xgb_cheat_prob": round(float(np.mean(probs)) * 100.0, 2),
        "mean_acpl": round(float(np.mean(acpls)), 2),
        "flagged_at_50": flagged_50,
        "flagged_at_75": flagged_75,
        "detection_rate_50": round(flagged_50 / len(probs), 4),
    }


def update_summary_with_threshold_and_external() -> dict[str, Any]:
    summary_path = REPORTS_DIR / "evaluation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    df = pd.read_csv(PROCESSED_DATA_DIR / "features.csv").dropna(subset=["label"]).copy()
    X = df[FEATURE_COLUMNS].copy()
    y = df["label"].astype(int).to_numpy()
    group_col = "player_group_id" if "player_group_id" in df.columns else "group_id"
    groups = df[group_col].astype(str).to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    _, test_idx = next(gss.split(X, y, groups))
    X_test, y_test = X.iloc[test_idx].copy(), y[test_idx]

    xgb_pipe = joblib.load(MODELS_DIR / "xgboost.joblib")
    threshold_analysis = _compute_threshold_analysis(xgb_pipe, X_test, y_test)
    external_tos = evaluate_external_tos_games(max_games=20)

    summary["threshold_analysis"] = threshold_analysis
    summary["external_tos_validation"] = external_tos
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Threshold analysis:", threshold_analysis)
    print("External TOS validation:", external_tos)
    return summary


if __name__ == "__main__":
    update_summary_with_threshold_and_external()
