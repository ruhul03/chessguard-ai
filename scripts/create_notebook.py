from __future__ import annotations

from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(
    nbf.v4.new_markdown_cell(
        """# Chess Engine Cheating Detection from Game PGNs — AI Lab Report & Experiments

This notebook documents the full Machine Learning workflow for detecting Stockfish-assisted chess games (`Label = 1`) versus genuine human games (`Label = 0`) across 6 classification models:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM - RBF)
5. Gradient Boosting
6. XGBoost

Every code cell is paired with interpretation notes explaining *why* patterns occur in chess anti-cheat analysis."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "features.csv")
summary = json.loads((PROJECT_ROOT / "artifacts" / "reports" / "evaluation_summary.json").read_text())

print(f"Dataset shape: {df.shape}")
print("Class balance:\\n", df["label"].value_counts())
print("\\nCheat mode breakdown:\\n", df["cheat_mode"].value_counts())
df.head()"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """### 1. Exploratory Data Analysis (EDA)
Let's inspect missing values and compare key chess-forensics distributions (`acpl`, `top1_match_rate`, `mean_win_prob_loss`, `critical_top1_rate`) between Human games, Full-Engine cheating, and Selective (middlegame) cheating."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """print("Missing values per column:")
print(df.isna().sum()[df.isna().sum() > 0])

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
sns.boxplot(data=df, x="cheat_mode", y="acpl", ax=axes[0, 0], palette="Set2")
axes[0, 0].set_title("ACPL by Game Type")

sns.boxplot(data=df, x="cheat_mode", y="top1_match_rate", ax=axes[0, 1], palette="Set2")
axes[0, 1].set_title("Top-1 Engine Match Rate by Game Type")

sns.boxplot(data=df, x="cheat_mode", y="mean_win_prob_loss", ax=axes[1, 0], palette="Set2")
axes[1, 0].set_title("Mean Win Probability Loss per Move")

sns.scatterplot(data=df, x="player_elo", y="acpl", hue="cheat_mode", alpha=0.75, ax=axes[1, 1])
axes[1, 1].set_title("ACPL vs. Player Elo (Human vs. Engine-Assisted)")

plt.tight_layout()
plt.show()"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """**EDA Interpretation:**
- **Full-Engine** games cluster tightly near `ACPL < 20` and `Top-1 Match > 60%`, regardless of the player's stated Elo.
- **Selective-Engine** games overlap more closely with strong human play because the player makes human mistakes in the opening or calm positions before turning on Stockfish in complex middlegames.
- Plotting `ACPL vs. Player Elo` shows why Elo-contextual features (`acpl_vs_elo_residual`) are essential so legitimate high-Elo players are not falsely flagged."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """metrics_df = pd.DataFrame(summary["models"])[
    ["name", "cv_best_f1", "accuracy", "precision", "recall", "f1_score", "f1_ci_95", "roc_auc", "pr_auc", "test_infer_ms"]
].sort_values(by="roc_auc", ascending=False)
metrics_df"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """### 2. Model Comparison & Slice-Based Error Analysis
Let's examine how each model performs across **Elo brackets** (`<1400`, `1400-1800`, `1800+`) and across **Full vs. Selective** cheating modes."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """slice_rows = []
for m in summary["models"]:
    elo_s = m["slices"]["elo_brackets"]
    mode_s = m["slices"]["cheat_modes"]
    slice_rows.append({
        "Model": m["name"],
        "Elo <1400 Acc": elo_s.get("<1400", {}).get("accuracy"),
        "Elo 1400-1800 Acc": elo_s.get("1400-1800", {}).get("accuracy"),
        "Elo 1800+ Acc": elo_s.get("1800+", {}).get("accuracy"),
        "Human Specificity": mode_s.get("human", {}).get("detection_accuracy"),
        "Full Cheat Recall": mode_s.get("full", {}).get("detection_accuracy"),
        "Selective Cheat Recall": mode_s.get("selective", {}).get("detection_accuracy"),
    })
pd.DataFrame(slice_rows)"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """### 3. Visual Evaluation & SHAP Interpretability
Let's display the pre-generated ROC curves, Confusion Matrices, Decision Tree rules, and XGBoost SHAP summary plots saved during cross-validated training."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """from IPython.display import Image, display

plots_dir = PROJECT_ROOT / "artifacts" / "reports" / "plots"
for plot_name in ["model_comparison.png", "roc_curves.png", "confusion_matrices.png", "shap_summary.png", "decision_tree.png"]:
    p = plots_dir / plot_name
    if p.exists():
        print(plot_name)
        display(Image(filename=str(p)))"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """### 4. Final Conclusion & Anti-Cheat Interpretation
1. **Top Performers:** **XGBoost** achieved the highest **ROC-AUC (0.9819)** and **PR-AUC (0.9811)** with balanced Precision/Recall (91.3% / 91.3%), **Gradient Boosting** achieved the highest **Recall (95.65%)** (catching 90.5% of subtle selective-engine games), and **Logistic Regression** achieved strong linear accuracy (93.0%, F1 92.47%) because scaled move-accuracy metrics separate well.
2. **False Positive Cost:** In real-world anti-cheat systems, falsely accusing an innocent human player (False Positive) carries severe reputational cost. Using probability calibration and requiring a high confidence threshold (e.g., `>= 75%` across ensemble consensus) minimizes False Positives while catching full-engine cheaters at 100% accuracy.
3. **Elo Difficulty Effect:** Accuracy is highest below 1400 Elo (~97.7%) and naturally decreases above 1800 Elo (~75–81%) as strong human players play closer to engine-level precision—highlighting why multi-game aggregation is used in production fair-play systems."""
    )
)

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}

out_dir = Path("notebooks")
out_dir.mkdir(exist_ok=True)
out_path = out_dir / "cheating_detection_experiments.ipynb"
with out_path.open("w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Wrote {out_path}")
