from __future__ import annotations

from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(
    nbf.v4.new_markdown_cell(
        """# Chess Engine Cheating Detection from Game PGNs — AI Lab Report & Experiments

This notebook documents the full Machine Learning workflow for detecting Stockfish-assisted chess games (`Label = 1`) versus genuine human games (`Label = 0`) across **7 supervised classification models**, **unsupervised K-Means clustering**, and **Monte Carlo anti-cheat simulation**:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM - RBF)
6. Gradient Boosting
7. XGBoost
8. Unsupervised K-Means Clustering + 2D PCA Projection
9. Monte Carlo Null-Hypothesis p-value Simulation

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
        """### 3. Unsupervised Learning: K-Means Clustering & PCA Discovery
We run `KMeans` (`k=2..8`) on standardized features (fitted strictly on the training split) and project test samples into 2D PCA space to examine whether Human vs. Engine-Assisted play forms natural clusters without labels."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """km = summary.get("unsupervised_kmeans", {})
print(f"Optimal k by Silhouette: {km.get('optimal_k')} (test silhouette={km.get('optimal_silhouette_test')})")
print(f"k=2 Alignment -> ARI={km.get('ari_k2')}, NMI={km.get('nmi_k2')}")
pd.DataFrame(km.get("cluster_profiles", []))"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """### 4. Monte Carlo Null-Hypothesis Simulation
For any player-game, `MonteCarloCheatSimulator` draws 2,000 Elo-matched human baseline trials to compute an empirical p-value (`P(human <= observed ACPL and human >= observed Top-1 match rate)`)."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """from src.models.monte_carlo import MonteCarloCheatSimulator

mc = MonteCarloCheatSimulator(n_simulations=2000)
sample_human = df[df["label"] == 0].iloc[0].to_dict()
sample_cheat = df[df["cheat_mode"] == "full"].iloc[0].to_dict()
print("Sample Human Game MC:", mc.simulate(sample_human))
print("Sample Full-Engine Game MC:", mc.simulate(sample_cheat))"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """### 5. Visual Evaluation, Clustering & SHAP Interpretability
Let's display the pre-generated model comparison, ROC curves, Confusion Matrices, K-Means PCA clusters, Decision Tree rules, and XGBoost SHAP summary plots."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """from IPython.display import Image, display

plots_dir = PROJECT_ROOT / "artifacts" / "reports" / "plots"
for plot_name in ["model_comparison.png", "roc_curves.png", "confusion_matrices.png", "kmeans_clustering.png", "shap_summary.png", "decision_tree.png"]:
    p = plots_dir / plot_name
    if p.exists():
        print(plot_name)
        display(Image(filename=str(p)))"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """### 6. Conclusion & Anti-Cheat Interpretation
1. **Supervised Models (KNN + Tree/Margin Ensembles):** Comparing linear (Logistic Regression), distance-based (KNN), kernel-based (SVM), single-tree (Decision Tree), bagging (Random Forest), and boosting (Gradient Boosting, XGBoost) classifiers shows how gradient-boosted trees and scaled linear/margin models separate engine-assisted accuracy profiles from human play.
2. **Unsupervised K-Means Clustering:** Without seeing any ground-truth labels, K-Means cleanly groups high-precision low-ACPL games into high-cheat-share clusters versus human clusters, validating the underlying feature structure.
3. **Monte Carlo Uncertainty & False Positive Control:** Pairing supervised probabilities with Monte Carlo Elo-matched p-values minimizes false accusations against legitimate strong players by checking whether a game's ACPL/Top-1 combination is statistically rare for their stated Elo."""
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
