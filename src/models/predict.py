from __future__ import annotations

from typing import Any

import joblib
import pandas as pd

from src.config import MODELS_DIR
from src.features.extractor import FEATURE_COLUMNS
from src.models.monte_carlo import MonteCarloCheatSimulator

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "xgboost": "XGBoost",
    "gradient_boosting": "Gradient Boosting",
    "random_forest": "Random Forest",
    "svm_rbf": "SVM (RBF)",
    "knn": "KNN",
    "decision_tree": "Decision Tree",
    "logistic_regression": "Logistic Regression",
}


class CheatingModelSuite:
    """Loads all 7 supervised ML pipelines, K-Means clusterer, and Monte Carlo simulator."""

    def __init__(self) -> None:
        self.models: dict[str, Any] = {}
        self.kmeans_bundle: dict[str, Any] | None = None
        self.monte_carlo = MonteCarloCheatSimulator()
        self.reload()

    def reload(self) -> None:
        self.models.clear()
        self.kmeans_bundle = None
        self.monte_carlo.reload()
        if not MODELS_DIR.exists():
            return
        for key in MODEL_DISPLAY_NAMES:
            path = MODELS_DIR / f"{key}.joblib"
            if path.exists():
                self.models[key] = joblib.load(path)
        km_path = MODELS_DIR / "kmeans_clustering.joblib"
        if km_path.exists():
            self.kmeans_bundle = joblib.load(km_path)

    def predict_player(self, features: dict[str, Any]) -> dict[str, Any]:
        """Run all loaded supervised models, K-Means cluster lookup, and Monte Carlo simulation."""
        if not self.models:
            return {"loaded": False, "predictions": [], "ensemble_cheat_probability": 0.0}

        row = pd.DataFrame([{col: features[col] for col in FEATURE_COLUMNS}])
        preds: list[dict[str, Any]] = []
        probs: list[float] = []

        for key, pipe in self.models.items():
            prob = float(pipe.predict_proba(row)[0, 1])
            label = int(prob >= 0.5)
            probs.append(prob)
            preds.append(
                {
                    "key": key,
                    "name": MODEL_DISPLAY_NAMES[key],
                    "cheat_probability": round(prob * 100.0, 2),
                    "prediction": "Engine-Assisted" if label == 1 else "Human",
                    "flagged": label == 1,
                }
            )

        xgb_entry = next((p for p in preds if p["key"] == "xgboost"), None)
        ensemble_prob = float(sum(probs) / len(probs)) * 100.0
        primary_prob = xgb_entry["cheat_probability"] if xgb_entry else round(ensemble_prob, 2)

        if primary_prob >= 75.0:
            risk_level = "High Suspicion"
        elif primary_prob >= 45.0:
            risk_level = "Moderate / Uncertain"
        else:
            risk_level = "Likely Human"

        cluster_id: int | None = None
        if self.kmeans_bundle is not None:
            scaled = self.kmeans_bundle["prep"].transform(row)
            cluster_id = int(self.kmeans_bundle["kmeans"].predict(scaled)[0])

        mc_result = self.monte_carlo.simulate(features)

        return {
            "loaded": True,
            "primary_model": "XGBoost" if xgb_entry else preds[0]["name"],
            "primary_cheat_probability": primary_prob,
            "ensemble_cheat_probability": round(ensemble_prob, 2),
            "risk_level": risk_level,
            "kmeans_cluster": cluster_id,
            "monte_carlo": mc_result,
            "predictions": preds,
        }
