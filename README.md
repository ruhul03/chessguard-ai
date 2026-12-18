# ChessGuard AI — Chess Engine Cheating Detection & Real-Time Analysis

An AI Lab (Category B: Machine Learning) project that detects Stockfish-assisted cheating from chess game PGNs using **6 ML classification models** (**Logistic Regression, Decision Tree, Random Forest, SVM, Gradient Boosting, and XGBoost**) paired with a **Chess.com-style React + FastAPI web interface** featuring real-time Stockfish move arrows and Win/Draw/Loss evaluation.

## Project Structure
- `src/engine/stockfish_analyzer.py`: Stockfish 19 UCI wrapper (`MultiPV=3`, `UCI_ShowWDL=true`, CPL, Win% loss, Chess.com-style move quality labels).
- `src/features/extractor.py`: 25 domain features per player-game (ACPL, median/IQR/std CPL, Top-1/2/3 match rates, critical-position accuracy, opening/middlegame/endgame phase splits, Elo-expected ACPL residuals).
- `src/data/build_dataset.py`: Streams real rated Blitz/Rapid/Classical human games from Lichess and generates controlled full & selective Stockfish-assisted games.
- `src/models/train.py`: Group-aware train/test split + 5-fold `StratifiedGroupKFold` GridSearchCV across all 6 models, bootstrap 95% CIs, slice analysis, and SHAP/ROC/Confusion Matrix plots.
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

### 3. Re-run ML Training or Tests (Optional)
```powershell
.\.venv\Scripts\python.exe -m src.models.train
.\.venv\Scripts\pytest.exe -v
```
