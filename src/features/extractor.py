from __future__ import annotations

from typing import Any

import numpy as np

from src.config import OPENING_SKIP_PLIES

FEATURE_COLUMNS: list[str] = [
    "player_elo",
    "num_eval_plies",
    "acpl",
    "median_cpl",
    "cpl_std",
    "cpl_iqr",
    "max_cpl",
    "zero_cpl_rate",
    "top1_match_rate",
    "top2_match_rate",
    "top3_match_rate",
    "blunder_rate",
    "mistake_rate",
    "inaccuracy_rate",
    "mean_win_prob_loss",
    "critical_top1_rate",
    "critical_acpl",
    "defensive_acpl",
    "opening_acpl",
    "middlegame_acpl",
    "endgame_acpl",
    "phase_acpl_drop",
    "max_top1_streak",
    "elo_expected_acpl",
    "acpl_vs_elo_residual",
]


def expected_acpl_for_elo(elo: float) -> float:
    """Smooth domain approximation of typical human ACPL by Elo rating."""
    return float(max(10.0, 135.0 * np.exp(-0.00075 * max(400.0, elo - 400.0))))


def _longest_streak(flags: list[bool]) -> int:
    best = 0
    cur = 0
    for flag in flags:
        if flag:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _safe_elo(raw_elo: Any, default: float = 1500.0) -> float:
    if raw_elo is None:
        return default
    try:
        val = float(str(raw_elo).strip())
        return val if 300.0 <= val <= 3500.0 else default
    except ValueError:
        return default


def extract_player_features(
    analysis: dict[str, Any],
    color: str,
    skip_opening_plies: int = OPENING_SKIP_PLIES,
) -> dict[str, Any]:
    """
    Compute ML features + auxiliary clock diagnostics for one side ('white' or 'black')
    from StockfishAnalyzer.analyze_pgn() output.
    """
    headers = analysis.get("headers", {})
    elo_key = "WhiteElo" if color == "white" else "BlackElo"
    player_elo = _safe_elo(headers.get(elo_key), default=1500.0)

    all_side_plies = [p for p in analysis["plies"] if p["color"] == color]
    eval_plies = [p for p in all_side_plies if p["ply"] > skip_opening_plies]
    if len(eval_plies) < 5:
        eval_plies = all_side_plies

    if not eval_plies:
        raise ValueError(f"No plies available to extract features for {color}.")

    cpls = np.array([float(p["cpl"]) for p in eval_plies], dtype=float)
    top1 = [bool(p["is_top1"]) for p in eval_plies]
    top2 = [bool(p["is_top2"]) for p in eval_plies]
    top3 = [bool(p["is_top3"]) for p in eval_plies]
    wp_losses = np.array([float(p["win_prob_loss"]) for p in eval_plies], dtype=float)

    acpl = float(np.mean(cpls))
    median_cpl = float(np.median(cpls))
    cpl_std = float(np.std(cpls))
    cpl_iqr = float(np.percentile(cpls, 75) - np.percentile(cpls, 25))
    max_cpl = float(np.max(cpls))
    zero_cpl_rate = float(np.mean(cpls <= 1.0))

    top1_rate = float(np.mean(top1))
    top2_rate = float(np.mean(top2))
    top3_rate = float(np.mean(top3))

    blunder_rate = float(np.mean(cpls >= 200.0))
    mistake_rate = float(np.mean((cpls >= 100.0) & (cpls < 200.0)))
    inaccuracy_rate = float(np.mean((cpls >= 50.0) & (cpls < 100.0)))

    # Critical / sharp positions where top-1 is significantly better than top-2
    crit_plies = [p for p in eval_plies if float(p.get("eval_gap_top1_top2", 0.0)) >= 80.0]
    if crit_plies:
        critical_top1_rate = float(np.mean([bool(p["is_top1"]) for p in crit_plies]))
        critical_acpl = float(np.mean([float(p["cpl"]) for p in crit_plies]))
    else:
        critical_top1_rate = top1_rate
        critical_acpl = acpl

    # Defensive accuracy when already down >= 100 cp
    def_plies = []
    for p in eval_plies:
        eval_white = float(p["eval_before_cp_white"])
        eval_mover = eval_white if color == "white" else -eval_white
        if eval_mover <= -100.0:
            def_plies.append(float(p["cpl"]))
    defensive_acpl = float(np.mean(def_plies)) if def_plies else acpl

    # Game phase splits (using global ply index)
    op_plies = [float(p["cpl"]) for p in all_side_plies if p["ply"] <= 24]
    mid_plies = [float(p["cpl"]) for p in all_side_plies if 25 <= p["ply"] <= 60]
    end_plies = [float(p["cpl"]) for p in all_side_plies if p["ply"] > 60]

    opening_acpl = float(np.mean(op_plies)) if op_plies else acpl
    middlegame_acpl = float(np.mean(mid_plies)) if mid_plies else acpl
    endgame_acpl = float(np.mean(end_plies)) if end_plies else middlegame_acpl
    phase_acpl_drop = opening_acpl - middlegame_acpl

    elo_exp = expected_acpl_for_elo(player_elo)
    acpl_residual = acpl - elo_exp

    features: dict[str, Any] = {
        "player_elo": round(player_elo, 1),
        "num_eval_plies": len(eval_plies),
        "acpl": round(acpl, 3),
        "median_cpl": round(median_cpl, 3),
        "cpl_std": round(cpl_std, 3),
        "cpl_iqr": round(cpl_iqr, 3),
        "max_cpl": round(max_cpl, 3),
        "zero_cpl_rate": round(zero_cpl_rate, 4),
        "top1_match_rate": round(top1_rate, 4),
        "top2_match_rate": round(top2_rate, 4),
        "top3_match_rate": round(top3_rate, 4),
        "blunder_rate": round(blunder_rate, 4),
        "mistake_rate": round(mistake_rate, 4),
        "inaccuracy_rate": round(inaccuracy_rate, 4),
        "mean_win_prob_loss": round(float(np.mean(wp_losses)), 5),
        "critical_top1_rate": round(critical_top1_rate, 4),
        "critical_acpl": round(critical_acpl, 3),
        "defensive_acpl": round(defensive_acpl, 3),
        "opening_acpl": round(opening_acpl, 3),
        "middlegame_acpl": round(middlegame_acpl, 3),
        "endgame_acpl": round(endgame_acpl, 3),
        "phase_acpl_drop": round(phase_acpl_drop, 3),
        "max_top1_streak": _longest_streak(top1),
        "elo_expected_acpl": round(elo_exp, 3),
        "acpl_vs_elo_residual": round(acpl_residual, 3),
    }

    # Auxiliary time management diagnostics (not fed to core ML models to avoid synthetic clock leakage)
    move_times = [
        float(p["move_time_seconds"])
        for p in eval_plies
        if p.get("move_time_seconds") is not None
    ]
    if len(move_times) >= 5:
        mt = np.array(move_times, dtype=float)
        mt_mean = float(np.mean(mt))
        mt_std = float(np.std(mt))
        features["aux_has_clock"] = True
        features["aux_move_time_mean"] = round(mt_mean, 2)
        features["aux_move_time_std"] = round(mt_std, 2)
        features["aux_move_time_cv"] = round(mt_std / max(mt_mean, 0.1), 3)
    else:
        features["aux_has_clock"] = False
        features["aux_move_time_mean"] = None
        features["aux_move_time_std"] = None
        features["aux_move_time_cv"] = None

    return features
