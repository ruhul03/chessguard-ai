# ChessGuard AI — Chess Engine Cheating Detection & Real-Time Analysis

An AI Lab (Machine Learning) project that detects Stockfish-assisted cheating from chess game PGNs using **7 Supervised ML models**, **Unsupervised K-Means Clustering**, and **Monte Carlo Null-Hypothesis Simulation**, paired with a **Chess.com-style React + FastAPI web interface** featuring real-time Stockfish move arrows and Win/Draw/Loss evaluation.

## Implemented Models & Algorithms

### 1. Supervised Classification Models (7 Models)
Trained and tuned with 5-fold `StratifiedGroupKFold` cross-validation on **2,636 balanced games** (`1,318` real Lichess human games + `1,318` full/selective Stockfish-assisted games; `2,111` train / `525` held-out test):

1. **SVM (RBF Kernel)** (`artifacts/models/svm_rbf.joblib`)
2. **XGBoost (`XGBClassifier`)** (`artifacts/models/xgboost.joblib`)
3. **Logistic Regression** (`artifacts/models/logistic_regression.joblib`)
4. **Gradient Boosting (`GradientBoostingClassifier`)** (`artifacts/models/gradient_boosting.joblib`)
5. **Random Forest (`RandomForestClassifier`)** (`artifacts/models/random_forest.joblib`)
6. **Decision Tree (`DecisionTreeClassifier`)** (`artifacts/models/decision_tree.joblib`)
7. **K-Nearest Neighbors (`KNeighborsClassifier`)** (`artifacts/models/knn.joblib`)

#### Test Benchmark Summary (525 Held-Out Games)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** | **93.14%** | 93.68% | **92.99%** | **93.33%** | 0.9653 |
| **XGBoost** | 92.76% | **93.96%** | 91.88% | 92.91% | **0.9712** |
| **Logistic Regression** | 91.81% | 91.61% | 92.62% | 92.11% | 0.9644 |
| **Gradient Boosting** | 91.81% | 92.86% | 91.14% | 91.99% | 0.9692 |
| **Random Forest** | 91.43% | 92.80% | 90.41% | 91.59% | 0.9602 |
| **Decision Tree** | 88.19% | 88.00% | 89.30% | 88.64% | 0.9371 |
| **KNN** (`k=25, distance`) | 86.67% | 84.30% | 91.14% | 87.59% | 0.9502 |

### 2. Unsupervised Learning
- **K-Means Clustering (`KMeans`) + 2D PCA** (`artifacts/models/kmeans_clustering.joblib`): Sweeps `k = 2..8` on standardized training features (optimal `k = 2`, Silhouette `0.3118` train / `0.3001` test, `ARI = 0.3727`, `NMI = 0.3120`) and separates human-dominant (`12.0%` cheat share) vs. engine-precision (`76.0%` cheat share) gameplay clusters without labels.

### 3. Statistical / Reasoning Under Uncertainty
- **Monte Carlo Null-Hypothesis Simulator** (`src/models/monte_carlo.py`): Runs `2,000` Elo-weighted Monte Carlo trials against the `1,318` human baseline games to estimate an empirical `joint_p_value`, `z_score_acpl`, and 95% expected human ACPL/Top-1 intervals for any analyzed PGN.

### 4. Chess Engine Integration
- **Stockfish 19 UCI Engine** (`src/engine/stockfish_analyzer.py`): Powers live `MultiPV=3` move suggestions, `UCI_ShowWDL` Win/Draw/Loss evaluation, Chess.com-style move quality classification (`Best`, `Excellent`, `Good`, `Inaccuracy`, `Mistake`, `Blunder`), and Elo-adjustable bot play (`Play vs. Stockfish`).

## Project Structure
- `src/engine/stockfish_analyzer.py`: Stockfish 19 UCI wrapper (`MultiPV=3`, `UCI_ShowWDL=true`, CPL, Win% loss, move quality labels).
- `src/features/extractor.py`: 25 domain features per player-game (ACPL, median/IQR/std CPL, Top-1/2/3 match rates, critical-position accuracy, opening/middlegame/endgame phase splits, Elo-expected ACPL residuals).
- `src/data/build_dataset.py`: Streams real rated Blitz/Rapid/Classical human games from Lichess, simulates full & selective Stockfish-assisted games, and supports `--expand` incremental dataset growth.
- `src/models/train.py`: Group-aware train/test split, 5-fold `StratifiedGroupKFold` GridSearchCV across all 7 supervised models, K-Means + PCA clustering, bootstrap 95% CIs, slice analysis, and SHAP/ROC/Confusion Matrix plots.
- `src/models/monte_carlo.py`: Elo-weighted Monte Carlo empirical p-value simulator.
- `src/models/predict.py`: Loads all 7 supervised models, K-Means clusterer, and Monte Carlo simulator for live inference.
- `src/api/main.py`: FastAPI REST + WebSocket backend (`/ws/live-analysis`, `/api/analyze-pgn`, `/api/model-metrics`, `/api/play-bot-move`).
- `frontend/`: React + Vite + Tailwind CSS + `react-chessboard` + `chess.js` + `Recharts` web app.
- `notebooks/cheating_detection_experiments.ipynb`: Executed AI Lab report notebook.

## Running the Project

### 1. Start the FastAPI Backend
```powershell
.\.venv\Scripts\uvicorn.exe src.api.main:app --reload --port 8000
```

### 2. Start the React Frontend
```powershell
cd frontend
npm run dev
```
Open `http://localhost:5173` in your browser.

### 3. Dataset Expansion, Training, or Tests (Optional)
```powershell
# Expand dataset further without recomputing existing rows
.\.venv\Scripts\python.exe -m src.data.build_dataset --expand --add-dual-human 200 --add-cheat 400 --workers 6

# Re-train all 7 supervised models + K-Means clustering
.\.venv\Scripts\python.exe -m src.models.train

# Run verification tests
.\.venv\Scripts\pytest.exe -v
```
