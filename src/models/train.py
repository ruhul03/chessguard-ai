from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from xgboost import XGBClassifier

from src.config import MODELS_DIR, PLOTS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from src.features.extractor import FEATURE_COLUMNS


def _bootstrap_f1_ci(
    y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 500, seed: int = 42
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(float(f1_score(y_true[idx], y_pred[idx], zero_division=0)))
    if not scores:
        return (0.0, 0.0)
    return (round(float(np.percentile(scores, 2.5)), 4), round(float(np.percentile(scores, 97.5)), 4))


def _build_model_specs() -> list[dict[str, Any]]:
    """Define the 6 ML models and hyperparameter grids for cross-validation."""
    return [
        {
            "key": "logistic_regression",
            "name": "Logistic Regression",
            "pipeline": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=2000, random_state=42)),
                ]
            ),
            "param_grid": {
                "clf__C": [0.1, 1.0, 10.0],
                "clf__class_weight": [None, "balanced"],
            },
        },
        {
            "key": "decision_tree",
            "name": "Decision Tree",
            "pipeline": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("clf", DecisionTreeClassifier(random_state=42)),
                ]
            ),
            "param_grid": {
                "clf__max_depth": [3, 4, 5, 7],
                "clf__min_samples_leaf": [5, 10, 20],
                "clf__criterion": ["gini", "entropy"],
            },
        },
        {
            "key": "random_forest",
            "name": "Random Forest",
            "pipeline": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("clf", RandomForestClassifier(random_state=42, n_jobs=-1)),
                ]
            ),
            "param_grid": {
                "clf__n_estimators": [150, 300],
                "clf__max_depth": [6, 10, None],
                "clf__min_samples_leaf": [2, 5],
            },
        },
        {
            "key": "svm_rbf",
            "name": "SVM (RBF)",
            "pipeline": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("clf", SVC(kernel="rbf", probability=True, random_state=42)),
                ]
            ),
            "param_grid": {
                "clf__C": [0.5, 1.0, 5.0, 10.0],
                "clf__gamma": ["scale", "auto"],
            },
        },
        {
            "key": "gradient_boosting",
            "name": "Gradient Boosting",
            "pipeline": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("clf", GradientBoostingClassifier(random_state=42)),
                ]
            ),
            "param_grid": {
                "clf__n_estimators": [100, 200],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [3, 4],
                "clf__subsample": [0.8, 1.0],
            },
        },
        {
            "key": "xgboost",
            "name": "XGBoost",
            "pipeline": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "clf",
                        XGBClassifier(
                            random_state=42,
                            eval_metric="logloss",
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__n_estimators": [150, 250],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [3, 5],
                "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.8, 1.0],
                "clf__reg_lambda": [1.0, 5.0],
            },
        },
    ]


def train_and_evaluate(dataset_csv: Path | None = None) -> dict[str, Any]:
    """Train all 6 ML models using strict group-aware splits, evaluate, and save artifacts."""
    if dataset_csv is None:
        dataset_csv = PROCESSED_DATA_DIR / "features.csv"

    df = pd.read_csv(dataset_csv)
    df = df.dropna(subset=["label"]).copy()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    X = df[FEATURE_COLUMNS].copy()
    y = df["label"].astype(int).to_numpy()
    groups = df["group_id"].astype(str).to_numpy()

    # Strict group-aware split BEFORE fitting any preprocessor
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]
    df_test = df.iloc[test_idx].copy()

    cv = StratifiedGroupKFold(n_splits=5)
    cv_splits = list(cv.split(X_train, y_train, groups_train))
    specs = _build_model_specs()

    results: list[dict[str, Any]] = []
    trained_models: dict[str, Pipeline] = {}
    roc_data: list[dict[str, Any]] = []
    cm_data: dict[str, list[list[int]]] = {}

    for spec in specs:
        key = spec["key"]
        name = spec["name"]
        print(f"\n=== Tuning & Training {name} ===")

        t0 = time.perf_counter()
        search = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=spec["param_grid"],
            scoring="f1",
            cv=cv_splits,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        train_seconds = time.perf_counter() - t0

        best_pipe: Pipeline = search.best_estimator_
        trained_models[key] = best_pipe
        joblib.dump(best_pipe, MODELS_DIR / f"{key}.joblib")

        t1 = time.perf_counter()
        y_pred = best_pipe.predict(X_test)
        y_prob = best_pipe.predict_proba(X_test)[:, 1]
        infer_ms = (time.perf_counter() - t1) * 1000.0

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))
        f1_ci = _bootstrap_f1_ci(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        cm_data[name] = cm.tolist()

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data.append({"name": name, "fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": roc_auc})

        # Slice analysis on test set by Elo bracket and cheat mode
        slice_metrics = _compute_slice_metrics(df_test, y_test, y_pred)

        clean_params = {
            k.replace("clf__", ""): v for k, v in search.best_params_.items()
        }

        row = {
            "key": key,
            "name": name,
            "cv_best_f1": round(float(search.best_score_), 4),
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "f1_ci_95": list(f1_ci),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "train_seconds": round(train_seconds, 2),
            "test_infer_ms": round(infer_ms, 2),
            "best_params": clean_params,
            "confusion_matrix": cm.tolist(),
            "slices": slice_metrics,
        }
        results.append(row)
        print(
            f"{name}: Acc={acc:.4f} Prec={prec:.4f} Rec={rec:.4f} "
            f"F1={f1:.4f} (95% CI {f1_ci}) ROC-AUC={roc_auc:.4f}"
        )

    # Feature importance from XGBoost (SHAP TreeExplainer + permutation importance fallback)
    xgb_pipe = trained_models["xgboost"]
    feature_importance = _compute_feature_importance(xgb_pipe, X_test, y_test)

    # Generate visual artifacts for report & frontend
    _save_plots(
        results=results,
        roc_data=roc_data,
        cm_data=cm_data,
        dt_pipe=trained_models["decision_tree"],
        xgb_pipe=xgb_pipe,
        X_test=X_test,
        feature_importance=feature_importance,
    )

    summary = {
        "dataset": {
            "total_samples": int(len(df)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "human_samples": int((y == 0).sum()),
            "cheat_samples": int((y == 1).sum()),
            "features": FEATURE_COLUMNS,
        },
        "models": results,
        "feature_importance": feature_importance,
    }

    summary_path = REPORTS_DIR / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full evaluation summary to {summary_path}")
    return summary


def _compute_slice_metrics(
    df_test: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    slices: dict[str, Any] = {"elo_brackets": {}, "cheat_modes": {}}
    elos = df_test["player_elo"].to_numpy()
    brackets = [
        ("<1400", elos < 1400),
        ("1400-1800", (elos >= 1400) & (elos < 1800)),
        ("1800+", elos >= 1800),
    ]
    for label, mask in brackets:
        if mask.sum() >= 5:
            slices["elo_brackets"][label] = {
                "count": int(mask.sum()),
                "accuracy": round(float(accuracy_score(y_true[mask], y_pred[mask])), 4),
                "f1": round(float(f1_score(y_true[mask], y_pred[mask], zero_division=0)), 4),
            }

    if "cheat_mode" in df_test.columns:
        modes = df_test["cheat_mode"].to_numpy()
        for mode in ["human", "full", "selective"]:
            mask = modes == mode
            if mask.sum() >= 5:
                # Recall on that slice (specificity for human)
                correct_rate = float(np.mean(y_true[mask] == y_pred[mask]))
                slices["cheat_modes"][mode] = {
                    "count": int(mask.sum()),
                    "detection_accuracy": round(correct_rate, 4),
                }
    return slices


def _compute_feature_importance(
    xgb_pipe: Pipeline, X_test: pd.DataFrame, y_test: np.ndarray
) -> list[dict[str, Any]]:
    """Compute SHAP mean |value| for XGBoost; fallback to permutation importance."""
    try:
        import shap

        imputer = xgb_pipe.named_steps["imputer"]
        clf = xgb_pipe.named_steps["clf"]
        X_imp = pd.DataFrame(imputer.transform(X_test), columns=FEATURE_COLUMNS)
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_imp)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        mean_abs = np.abs(shap_vals).mean(axis=0)
        method = "shap_tree_explainer"
    except Exception as exc:
        print(f"[warn] SHAP TreeExplainer failed ({exc}); using permutation importance.")
        perm = permutation_importance(xgb_pipe, X_test, y_test, n_repeats=10, random_state=42)
        mean_abs = perm.importances_mean
        method = "permutation_importance"

    items = [
        {"feature": col, "importance": round(float(val), 5), "method": method}
        for col, val in zip(FEATURE_COLUMNS, mean_abs)
    ]
    items.sort(key=lambda d: d["importance"], reverse=True)
    return items


def _save_plots(
    results: list[dict[str, Any]],
    roc_data: list[dict[str, Any]],
    cm_data: dict[str, list[list[int]]],
    dt_pipe: Pipeline,
    xgb_pipe: Pipeline,
    X_test: pd.DataFrame,
    feature_importance: list[dict[str, Any]],
) -> None:
    sns.set_theme(style="darkgrid")

    # 1. Model comparison grouped bar chart
    res_df = pd.DataFrame(results)
    melted = res_df.melt(
        id_vars=["name"],
        value_vars=["accuracy", "precision", "recall", "f1_score"],
        var_name="Metric",
        value_name="Score",
    )
    plt.figure(figsize=(11, 5.5))
    ax = sns.barplot(data=melted, x="name", y="Score", hue="Metric", palette="viridis")
    ax.set_ylim(0.5, 1.03)
    ax.set_title("Model Performance Comparison (Test Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "model_comparison.png", dpi=180)
    plt.close()

    # 2. ROC Curves
    plt.figure(figsize=(8, 6))
    for item in roc_data:
        plt.plot(item["fpr"], item["tpr"], lw=2, label=f"{item['name']} (AUC={item['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Chance")
    plt.xlabel("False Positive Rate (Innocent Flagged)")
    plt.ylabel("True Positive Rate (Cheater Caught)")
    plt.title("ROC Curves Across 6 ML Models", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_curves.png", dpi=180)
    plt.close()

    # 3. Confusion Matrices grid (2x3)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, (name, cm) in zip(axes.flat, cm_data.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Human", "Cheat"],
            yticklabels=["Human", "Cheat"],
        )
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.suptitle("Confusion Matrices (Test Set)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrices.png", dpi=180)
    plt.close()

    # 4. Feature Importance (top 15)
    top_fi = pd.DataFrame(feature_importance[:15])
    plt.figure(figsize=(9, 6))
    sns.barplot(data=top_fi, x="importance", y="feature", palette="magma")
    plt.title("Top 15 Predictive Features (XGBoost)", fontsize=13, fontweight="bold")
    plt.xlabel("Mean |SHAP Value| / Importance")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "feature_importance.png", dpi=180)
    plt.close()

    # 5. Decision Tree rules visualization
    plt.figure(figsize=(16, 8))
    plot_tree(
        dt_pipe.named_steps["clf"],
        feature_names=FEATURE_COLUMNS,
        class_names=["Human", "Cheating"],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=8,
    )
    plt.title("Decision Tree Interpretable Rules (Top 3 Levels)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "decision_tree.png", dpi=180)
    plt.close()

    # 6. SHAP Beeswarm Summary Plot if available
    try:
        import shap

        imputer = xgb_pipe.named_steps["imputer"]
        clf = xgb_pipe.named_steps["clf"]
        X_imp = pd.DataFrame(imputer.transform(X_test), columns=FEATURE_COLUMNS)
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_imp)
        plt.figure(figsize=(9, 6))
        shap.summary_plot(shap_vals, X_imp, max_display=15, show=False)
        plt.title("SHAP Summary Plot (XGBoost)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "shap_summary.png", dpi=180, bbox_inches="tight")
        plt.close()
    except Exception:
        pass


if __name__ == "__main__":
    train_and_evaluate()
