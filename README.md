# ChessGuard AI — Chess Engine Cheating Detection & Real-Time Analysis

An AI Lab (Machine Learning) project that detects Stockfish-assisted cheating from chess game PGNs using **7 Supervised ML models**, **Unsupervised K-Means Clustering**, **Local/Global SHAP Explainability**, and **Monte Carlo Null-Hypothesis Simulation**, paired with a **Chess.com-style React + FastAPI web interface** featuring real-time Stockfish move arrows, Win/Draw/Loss evaluation, chess clocks, and multi-game audits.

## Implemented Models & Algorithms

### 1. Supervised Classification Models (7 Models)
Trained and tuned with 5-fold `StratifiedGroupKFold` cross-validation grouped by connected-component player identity (`player_group_id`) across **24 game-quality features** on **2,636 balanced games** (`1,318` real Lichess human games + `1,318` full/selective Stockfish-assisted games; `2,127` train / `509` held-out test):

1. **SVM (RBF Kernel)** (`artifacts/models/svm_rbf.joblib`)
2. **XGBoost (`XGBClassifier`)** (`artifacts/models/xgboost.joblib`)
3. **Logistic Regression** (`artifacts/models/logistic_regression.joblib`)
4. **Gradient Boosting (`GradientBoostingClassifier`)** (`artifacts/models/gradient_boosting.joblib`)
5. **Random Forest (`RandomForestClassifier`)** (`artifacts/models/random_forest.joblib`)
6. **Decision Tree (`DecisionTreeClassifier`)** (`artifacts/models/decision_tree.joblib`)
7. **K-Nearest Neighbors (`KNeighborsClassifier`)** (`artifacts/models/knn.joblib`)

#### Test Benchmark Summary (509 Held-Out Games, Player-Grouped Split)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** | **89.00%** | 87.55% | **90.98%** | **89.23%** | 0.9493 |
| **Logistic Regression** | 88.80% | 87.50% | 90.59% | 89.02% | 0.9491 |
| **XGBoost** | 88.61% | **87.74%** | 89.80% | 88.76% | **0.9502** |
| **Gradient Boosting** | 88.41% | 87.40% | 89.80% | 88.59% | 0.9495 |
| **Random Forest** | 87.82% | 86.42% | 89.80% | 88.08% | 0.9436 |
| **Decision Tree** | 86.64% | 84.76% | 89.41% | 87.02% | 0.9303 |
| **KNN** | 83.89% | 81.23% | 88.24% | 84.59% | 0.9231 |

#### Precision-First Threshold Calibration (XGBoost)
- At `P >= 0.50`: `87.74%` Precision, `89.80%` Recall, `12.60%` False Positive Rate (`32` false positives).
- At `P >= 0.75`: `92.00%` Precision, `81.18%` Recall, `7.09%` False Positive Rate (`18` false positives).
- At `P >= 0.85`: `93.85%` Precision, `71.76%` Recall, `4.72%` False Positive Rate (`12` false positives).
- At `P >= 0.90`: **`94.97%` Precision**, `59.22%` Recall, **`3.15%` False Positive Rate** (`8` false positives).

### 2. Unsupervised Learning
- **K-Means Clustering (`KMeans`) + 2D PCA** (`artifacts/models/kmeans_clustering.joblib`): Sweeps `k = 2..8` on standardized training features (optimal `k = 2`, Silhouette `0.3196` train / `0.3247` test, `ARI = 0.3167`, `NMI = 0.2771`) and separates human-dominant (`11.8%` cheat share) vs. engine-precision (`72.4%` cheat share) gameplay clusters without labels.

### 3. Explainability & Statistical Reasoning
- **Per-Game Local SHAP (`TreeExplainer`)**: Explains each individual cheating verdict by surfacing the top 4 feature drivers pushing XGBoost toward `Engine-Assisted` or `Human`.
- **Monte Carlo Null-Hypothesis Simulator** (`src/models/monte_carlo.py`): Runs `2,000` Elo-weighted Monte Carlo trials against the train-only human baseline (`data/processed/train_human_priors.csv`) to estimate an empirical `joint_p_value`, `z_score_acpl`, and 95% expected human ACPL/Top-1 intervals.

### 4. Web GUI Features (`frontend/`)
- **Live Board & Real-Time Engine (`LiveBoardTab.tsx`):**
  - Stockfish `MultiPV` (`1–5` lines) with interruptible C++ search cancellation, configurable think time (`0.1s` / `0.25s` / `0.5s`), live depth & NPS readout, color-coded suggestion arrows, and Win/Draw/Loss evaluation bar.
  - Full chess rules: en passant (with target + captured pawn highlights and `e.p.` tags), pawn promotion picker + `Auto-Q` toggle, castling, checked-king red glow, threefold repetition, 50-move clock, insufficient material, stalemate, draw claims, and resigns.
  - **Play vs. Stockfish** (`800–2600` Elo) with **premoves**, **chess clocks** (`Untimed`, `3+2`, `5+0`, `10+0`), **Tactical Vision** (hanging-piece highlights), **live ECO opening detection**, **board themes** (`Green`, `Wood`, `Slate`), **real recorded acoustic wooden board sounds**, **Copy/Save PNG/PGN/FEN**, **PGN import**, **one-click Game Review & Cheating Check**, and **`localStorage` session persistence**.
- **Game Review & Coaching (`GameReviewTab.tsx`):**
  - Separate Chess.com-style post-game review tab (`POST /api/review-game`, `WS /ws/review-game`) with circular classification badges + on-board square corner stamps, unified White vs. Black comparison card, CAPS Accuracy %, estimated game ratings, Opening/Middlegame/Endgame phase accuracy, and 10-tier move tags (`Brilliant !!`, `Great !`, `Best ★`, `Excellent ✓`, `Good •`, `Book 📖`, `Inaccuracy ?!`, `Mistake ?`, `Miss ×`, `Blunder ??`).
  - Coach speech bubble, interactive **Retry Move** (drag or click-to-move with legal dots) on mistakes/blunders/misses, **Show Follow-Up** (`pv_san` stepper), Key Moments walkthrough, monochrome Eval Advantage / Win% graph, auto-play replay, classic grandmaster presets, Lichess URL import, **Export Annotated PGN**, and zero-rework handoff to **Check Cheating** via `POST /api/score-plies`.
- **PGN Cheating Detector (`CheatingDetectorTab.tsx`):**
  - Streaming ply-by-ply WebSocket analysis (plus shared backend Stockfish LRU caching & instant `/api/score-plies` scoring from Game Review), Lichess URL/ID import, sample games, 7-model verdicts, local SHAP drivers, Monte Carlo diagnostics, CAPS Accuracy % & move quality breakdown, tri-mode **Win% / CPL Spikes / Move Time (s)** chart, streaming **Multi-Game Player Audit** (`WS /ws/analyze-batch-pgn`), and instant **Open in Live Board / Game Review**.
- **ML & Clustering Benchmarks (`ModelComparisonTab.tsx`):**
  - Sortable 7-model benchmark table, Elo-bracket slice chart (`<1400`, `1400–1800`, `1800+`), Precision-first threshold calibration table, K-Means cluster table, SHAP feature importances, and click-to-zoom report plots.

## Project Structure
- `src/engine/stockfish_analyzer.py`: Stockfish 19 UCI wrapper (`MultiPV`, `UCI_ShowWDL`, depth/nps, interruptible search, CPL, Win% loss, PV SANs, move quality labels).
- `src/engine/game_review.py`: Post-game review builder (ECO book detection, Brilliant/Great/Miss/Book move tagging, phase accuracy, estimated rating, coach commentary, and key moments).
- `src/features/extractor.py`: 24 domain features per player-game (ACPL, median/IQR/std CPL, Top-1/2/3 match rates, critical-position accuracy, opening/middlegame/endgame phase splits, Elo-expected ACPL residuals).
- `src/data/build_dataset.py`: Streams real rated Blitz/Rapid/Classical human games from Lichess, simulates full & selective Stockfish-assisted games, and supports `--expand` incremental dataset growth.
- `src/models/train.py`: Group-aware train/test split, 5-fold `StratifiedGroupKFold` GridSearchCV across all 7 supervised models, K-Means + PCA clustering, threshold calibration, bootstrap 95% CIs, slice analysis, and SHAP/ROC/Confusion Matrix plots.
- `src/models/eval_external.py`: Threshold calibration & Lichess `tosViolation` external sanity check.
- `src/models/monte_carlo.py`: Elo-weighted Monte Carlo empirical p-value simulator.
- `src/models/predict.py`: Thread-safe `CheatingModelSuite` loading all 7 supervised models, K-Means clusterer, cached XGBoost SHAP explainer, and Monte Carlo simulator.
- `src/api/main.py`: FastAPI REST + WebSocket backend (`/ws/live-analysis`, `/ws/analyze-pgn`, `/ws/review-game`, `/ws/analyze-batch-pgn`, `/api/analyze-pgn`, `/api/review-game`, `/api/score-plies`, `/api/analyze-batch-pgn`, `/api/fetch-lichess-game`, `/api/model-metrics`, `/api/play-bot-move`) with `lifespan` cleanup, warm Stockfish instances, LRU PGN cache, and built frontend serving.
- `frontend/`: React + Vite + Tailwind CSS + `react-chessboard` + `chess.js` + `Recharts` web app.
- `notebooks/cheating_detection_experiments.ipynb`: Executed AI Lab report notebook.
- `start.ps1`: One-command launcher that builds the frontend if needed and serves the full app at `http://127.0.0.1:8000`.

## Running the Project

### Option A: One-Command Launch (Recommended)
```powershell
.\start.ps1
```
Opens `http://127.0.0.1:8000` with both the API and UI served together.

### Option B: Development Mode (Two Terminals)
1. **Start the FastAPI Backend:**
   ```powershell
   .\.venv\Scripts\uvicorn.exe src.api.main:app --reload --port 8000
   ```
2. **Start the React Frontend:**
   ```powershell
   cd frontend
   npm run dev
   ```
   Open `http://localhost:5173`.

### Dataset Expansion, Training, or Tests (Optional)
```powershell
# Expand dataset further without recomputing existing rows
.\.venv\Scripts\python.exe -m src.data.build_dataset --expand --add-dual-human 200 --add-cheat 400 --workers 6

# Re-train all 7 supervised models + K-Means clustering + threshold calibration
.\.venv\Scripts\python.exe -m src.models.train

# Run verification tests
.\.venv\Scripts\pytest.exe -v
```
