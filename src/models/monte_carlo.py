from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR


class MonteCarloCheatSimulator:
    """
    Monte Carlo null-hypothesis simulator for chess anti-cheat analysis.
    Estimates the empirical probability (p-value) that an unassisted human player
    of similar Elo achieves the observed ACPL and Top-1 engine match rate.
    """

    def __init__(self, n_simulations: int = 2000, seed: int = 42) -> None:
        self.n_simulations = n_simulations
        self.seed = seed
        self._human_df: pd.DataFrame | None = None
        self.reload()

    def reload(self) -> None:
        priors_path = PROCESSED_DATA_DIR / "train_human_priors.csv"
        csv_path = priors_path if priors_path.exists() else (PROCESSED_DATA_DIR / "features.csv")
        if not csv_path.exists():
            self._human_df = None
            return
        df = pd.read_csv(csv_path)
        if "label" in df.columns:
            df = df[df["label"] == 0]
        self._human_df = df[
            ["player_elo", "acpl", "top1_match_rate", "mean_win_prob_loss", "num_eval_plies"]
        ].dropna().reset_index(drop=True)

    def simulate(self, features: dict[str, Any]) -> dict[str, Any]:
        if self._human_df is None or len(self._human_df) < 20:
            return {"available": False}

        elo = float(features.get("player_elo", 1500.0))
        obs_acpl = float(features.get("acpl", 50.0))
        obs_top1 = float(features.get("top1_match_rate", 0.3))
        obs_plies = max(10.0, float(features.get("num_eval_plies", 30.0)))

        # Elo-weighted sampling from real human games (Gaussian kernel sigma = 250 Elo)
        elos = self._human_df["player_elo"].to_numpy()
        weights = np.exp(-0.5 * ((elos - elo) / 250.0) ** 2)
        if weights.sum() <= 1e-9:
            weights = np.ones_like(elos)
        probs = weights / weights.sum()

        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(self._human_df), size=self.n_simulations, replace=True, p=probs)

        base_acpl = self._human_df["acpl"].to_numpy()[idx]
        base_top1 = self._human_df["top1_match_rate"].to_numpy()[idx]
        base_plies = np.maximum(10.0, self._human_df["num_eval_plies"].to_numpy()[idx])

        # Incorporate Monte Carlo game-length sampling jitter
        scale_factor = np.sqrt(base_plies / obs_plies)
        acpl_std = float(np.std(base_acpl))
        top1_std = float(np.std(base_top1))

        sim_acpl = np.clip(
            base_acpl + rng.normal(0.0, 0.12 * acpl_std, size=self.n_simulations) * scale_factor,
            0.0,
            500.0,
        )
        sim_top1 = np.clip(
            base_top1 + rng.normal(0.0, 0.12 * top1_std, size=self.n_simulations) * scale_factor,
            0.0,
            1.0,
        )

        p_acpl = float(np.mean(sim_acpl <= obs_acpl))
        p_top1 = float(np.mean(sim_top1 >= obs_top1))
        joint_p = float(np.mean((sim_acpl <= obs_acpl) & (sim_top1 >= obs_top1)))

        mean_h_acpl = float(np.mean(sim_acpl))
        std_h_acpl = max(1.0, float(np.std(sim_acpl)))
        z_acpl = (obs_acpl - mean_h_acpl) / std_h_acpl

        if joint_p < 0.01:
            verdict = "Statistically Anomalous (p < 0.01)"
        elif joint_p < 0.05:
            verdict = "Suspicious Outlier (p < 0.05)"
        else:
            verdict = "Consistent with Human Elo"

        return {
            "available": True,
            "n_simulations": self.n_simulations,
            "joint_p_value": round(joint_p, 4),
            "p_value_acpl": round(p_acpl, 4),
            "p_value_top1": round(p_top1, 4),
            "z_score_acpl": round(z_acpl, 2),
            "expected_human_acpl_mean": round(mean_h_acpl, 1),
            "expected_human_acpl_95": [
                round(float(np.percentile(sim_acpl, 2.5)), 1),
                round(float(np.percentile(sim_acpl, 97.5)), 1),
            ],
            "expected_human_top1_95": [
                round(float(np.percentile(sim_top1, 2.5)), 3),
                round(float(np.percentile(sim_top1, 97.5)), 3),
            ],
            "verdict": verdict,
        }
