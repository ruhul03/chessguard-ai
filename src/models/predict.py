from __future__ import annotations

from typing import Any

import joblib
import pandas as pd

from src.config import MODELS_DIR
from src.features.extractor import FEATURE_COLUMNS

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "xgboost": "XGBoost",
    "gradient_boosting": "Gradient Boosting",
    "random_forest": "Random Forest",
    "svm_rbf": "SVM (RBF)",
    "decision_tree": "Decision Tree",
    "logistic_regression": "Logistic Regression",
}


class CheatingModelSuite:
    """Loads all trained ML pipelines and scores extracted player-game features."""

    def __init__(self) -> None:
        self.models: dict[str, Any] = {}
        self.reload()

    def reload(self) -> None:
        self.models.clear()
        if not MODELS_DIR.exists():
            return
        for key in MODEL_DISPLAY_NAMES:
            path = MODELS_DIR / f"{key}.joblib"
            if path.exists():
                self.models[key] = joblib.load(path)

    def predict_player(self, features: dict[str, Any]) -> dict[str, Any]:
        """Run all loaded models on one player's extracted feature dictionary."""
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

        # Primary verdict weighted toward top tree models if available, plus mean across all
        xgb_entry = next((p for p in preds if p["key"] == "xgboost"), None)
        ensemble_prob = float(sum(probs) / len(probs)) * 100.0
        primary_prob = xgb_entry["cheat_probability"] if xgb_entry else round(ensemble_prob, 2)

        if primary_prob >= 75.0:
            risk_level = "High Suspicion"
        elif primary_prob >= 45.0:
            risk_level = "Moderate / Uncertain"
        else:
            risk_level = "Likely Human"

        return {
            "loaded": True,
            "primary_model": "XGBoost" if xgb_entry else preds[0]["name"],
            "primary_cheat_probability": primary_prob,
            "ensemble_cheat_probability": round(ensemble_prob, 2),
            "risk_level": risk_level,
            "predictions": preds,
        }
