from __future__ import annotations

import asyncio
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import chess
import chess.engine
import requests
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    LIVE_ANALYSIS_TIME,
    PLOTS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    find_stockfish_binary,
)
from src.engine.stockfish_analyzer import StockfishAnalyzer
from src.features.extractor import extract_player_features
from src.models.predict import CheatingModelSuite

app = FastAPI(
    title="Chess Engine Cheating Detection & Live Analysis API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if PLOTS_DIR.exists():
    app.mount("/api/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")

model_suite = CheatingModelSuite()
engine_executor = ThreadPoolExecutor(max_workers=2)


class AnalyzePGNRequest(BaseModel):
    pgn: str = Field(..., min_length=5)
    time_per_ply: float = Field(default=0.04, ge=0.01, le=0.5)


class EvaluateFENRequest(BaseModel):
    fen: str
    time_limit: float = Field(default=LIVE_ANALYSIS_TIME, ge=0.02, le=2.0)
    multipv: int = Field(default=3, ge=1, le=5)


class BotMoveRequest(BaseModel):
    fen: str
    elo: int = Field(default=1500, ge=600, le=3000)
    time_limit: float = Field(default=0.25, ge=0.05, le=2.0)


class FetchLichessRequest(BaseModel):
    url_or_id: str = Field(..., min_length=4)


@app.get("/api/health")
def health() -> dict[str, Any]:
    sf_ok = False
    sf_path = None
    try:
        sf_path = str(find_stockfish_binary())
        sf_ok = True
    except FileNotFoundError:
        pass

    return {
        "status": "ok",
        "stockfish_available": sf_ok,
        "stockfish_path": sf_path,
        "models_loaded": list(model_suite.models.keys()),
    }


@app.get("/api/model-metrics")
def get_model_metrics() -> dict[str, Any]:
    summary_path = REPORTS_DIR / "evaluation_summary.json"
    if not summary_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Evaluation summary not found. Run ML training first.",
        )
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    available_plots = (
        [p.name for p in sorted(PLOTS_DIR.glob("*.png"))] if PLOTS_DIR.exists() else []
    )
    data["plots"] = [f"/api/plots/{name}" for name in available_plots]
    return data


@app.get("/api/sample-pgns")
def get_sample_pgns() -> dict[str, str]:
    samples_path = PROCESSED_DATA_DIR / "sample_pgns.json"
    if samples_path.exists():
        data = json.loads(samples_path.read_text(encoding="utf-8"))
        # Generate & cache a selective-engine sample if missing
        if not data.get("selective_cheating_game") and data.get("human_game"):
            try:
                from src.data.build_dataset import generate_cheating_pgn

                sf_path = find_stockfish_binary()
                data["selective_cheating_game"] = generate_cheating_pgn(
                    seed_pgn=data["human_game"],
                    cheat_color=chess.BLACK,
                    mode="selective",
                    rng=random.Random(77),
                    sf_path=sf_path,
                )
                samples_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            except Exception:
                pass
        return data

    # Fallback built-in Opera Game PGN
    return {
        "human_game": (
            '[Event "Paris"]\n[Site "Paris FRA"]\n[White "Morphy, Paul"]\n'
            '[Black "Duke Karl / Count Isouard"]\n[WhiteElo "2400"]\n[BlackElo "1700"]\n'
            '[Result "1-0"]\n\n'
            "1. e4 e5 2. Nf3 d6 3. d4 Bg4 4. dxe5 Bxf3 5. Qxf3 dxe5 6. Bc4 Nf6 "
            "7. Qb3 Qe7 8. Nc3 c6 9. Bg5 b5 10. Nxb5 cxb5 11. Bxb5+ Nbd7 12. O-O-O Rd8 "
            "13. Rxd7 Rxd7 14. Rd1 Qe6 15. Bxd7+ Nxd7 16. Qb8+ Nxb8 17. Rd8# 1-0"
        ),
        "cheating_game": "",
        "selective_cheating_game": "",
    }


@app.post("/api/fetch-lichess-game")
def fetch_lichess_game(req: FetchLichessRequest) -> dict[str, str]:
    raw = req.url_or_id.strip()
    m = re.search(r"(?:lichess\.org/)?([A-Za-z0-9]{8})", raw)
    if not m:
        raise HTTPException(
            status_code=400,
            detail="Provide a valid Lichess game URL or 8-character game ID.",
        )
    game_id = m.group(1)
    url = f"https://lichess.org/game/export/{game_id}"
    try:
        resp = requests.get(
            url,
            params={"clocks": "true", "evals": "false", "opening": "true"},
            headers={"Accept": "application/x-chess-pgn"},
            timeout=15,
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Failed to contact Lichess: {exc}") from exc

    if resp.status_code != 200 or not resp.text.strip():
        raise HTTPException(
            status_code=404,
            detail=f"Lichess game '{game_id}' not found (status {resp.status_code}).",
        )
    return {"game_id": game_id, "pgn": resp.text}


def _run_fen_eval(fen: str, time_limit: float, multipv: int) -> dict[str, Any]:
    with StockfishAnalyzer(threads=2, hash_mb=64) as analyzer:
        return analyzer.evaluate_fen(fen=fen, time_limit=time_limit, multipv=multipv)


@app.post("/api/evaluate-fen")
async def evaluate_fen(req: EvaluateFENRequest) -> dict[str, Any]:
    try:
        chess.Board(req.fen)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}") from exc

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        engine_executor, _run_fen_eval, req.fen, req.time_limit, req.multipv
    )


def _run_pgn_analysis(
    pgn: str,
    time_per_ply: float,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    with StockfishAnalyzer(threads=2, hash_mb=64) as analyzer:
        analysis = analyzer.analyze_pgn(
            pgn_text=pgn,
            time_per_ply=time_per_ply,
            multipv=3,
            max_plies=180,
            on_progress=on_progress,
        )

    model_suite.reload()
    reports: dict[str, Any] = {}
    for side in ("white", "black"):
        try:
            feats = extract_player_features(analysis, color=side)
            verdict = model_suite.predict_player(feats)
            reports[side] = {"features": feats, "verdict": verdict}
        except ValueError as exc:
            reports[side] = {"error": str(exc)}

    return {
        "headers": analysis["headers"],
        "total_plies": analysis["total_plies"],
        "plies": analysis["plies"],
        "white_report": reports.get("white"),
        "black_report": reports.get("black"),
    }


@app.post("/api/analyze-pgn")
async def analyze_pgn(req: AnalyzePGNRequest) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(
            engine_executor, _run_pgn_analysis, req.pgn, req.time_per_ply
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _play_bot_move_sync(fen: str, elo: int, time_limit: float) -> dict[str, Any]:
    board = chess.Board(fen)
    if board.is_game_over():
        return {"is_game_over": True, "fen": fen, "move": None}

    sf_path = find_stockfish_binary()
    with chess.engine.SimpleEngine.popen_uci(str(sf_path)) as eng:
        if elo >= 1320 and "UCI_LimitStrength" in eng.options:
            eng.configure({"Threads": 1, "UCI_LimitStrength": True, "UCI_Elo": min(2850, elo)})
        else:
            skill = max(0, min(20, int((elo - 600) / 100)))
            eng.configure({"Threads": 1, "UCI_LimitStrength": False, "Skill Level": skill})
        res = eng.play(board, chess.engine.Limit(time=time_limit))
        if res.move is None:
            return {"is_game_over": True, "fen": fen, "move": None}
        san = board.san(res.move)
        uci = res.move.uci()
        board.push(res.move)
        return {
            "is_game_over": board.is_game_over(),
            "fen": board.fen(),
            "move": {"uci": uci, "san": san},
        }


@app.post("/api/play-bot-move")
async def play_bot_move(req: BotMoveRequest) -> dict[str, Any]:
    try:
        chess.Board(req.fen)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}") from exc

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        engine_executor, _play_bot_move_sync, req.fen, req.elo, req.time_limit
    )


@app.websocket("/ws/analyze-pgn")
async def ws_analyze_pgn(websocket: WebSocket) -> None:
    """Analyze a PGN while streaming ply-by-ply progress over WebSocket."""
    await websocket.accept()
    try:
        req = await websocket.receive_json()
        pgn = str(req.get("pgn", ""))
        time_per_ply = float(req.get("time_per_ply", 0.04))
        if len(pgn.strip()) < 5:
            await websocket.send_json({"type": "error", "detail": "PGN text is empty."})
            return

        loop = asyncio.get_running_loop()

        def progress_cb(ply: int, total: int, san: str) -> None:
            asyncio.run_coroutine_threadsafe(
                websocket.send_json(
                    {"type": "progress", "ply": ply, "total_plies": total, "san": san}
                ),
                loop,
            )

        result = await loop.run_in_executor(
            engine_executor, _run_pgn_analysis, pgn, time_per_ply, progress_cb
        )
        await websocket.send_json({"type": "complete", "result": result})
    except WebSocketDisconnect:
        pass
    except ValueError as exc:
        try:
            await websocket.send_json({"type": "error", "detail": str(exc)})
        except Exception:
            pass
    except Exception as exc:
        try:
            await websocket.send_json({"type": "error", "detail": f"Analysis error: {exc}"})
        except Exception:
            pass


@app.websocket("/ws/live-analysis")
async def ws_live_analysis(websocket: WebSocket) -> None:
    """
    Persistent WebSocket for real-time Chess.com-style suggestions & WDL eval bar.
    Keeps one warm Stockfish instance per connection and always prioritizes the latest FEN.
    """
    await websocket.accept()
    analyzer = StockfishAnalyzer(threads=2, hash_mb=64)
    latest_request: dict[str, Any] | None = None
    request_event = asyncio.Event()
    closed = False

    async def reader_loop() -> None:
        nonlocal latest_request, closed
        try:
            while True:
                data = await websocket.receive_json()
                latest_request = data
                request_event.set()
        except WebSocketDisconnect:
            closed = True
            request_event.set()
        except Exception:
            closed = True
            request_event.set()

    async def eval_loop() -> None:
        nonlocal latest_request
        loop = asyncio.get_running_loop()
        while not closed:
            await request_event.wait()
            request_event.clear()
            if closed:
                break

            req = latest_request
            if not req or "fen" not in req:
                continue

            fen = str(req["fen"])
            multipv = int(req.get("multipv", 3))
            time_limit = float(req.get("time_limit", LIVE_ANALYSIS_TIME))

            try:
                chess.Board(fen)
            except ValueError:
                await websocket.send_json({"error": "Invalid FEN", "fen": fen})
                continue

            # Pass 1: quick snappy preview (0.05s) so UI updates immediately
            fast_res = await loop.run_in_executor(
                None,
                analyzer.evaluate_fen,
                fen,
                min(0.05, time_limit),
                None,
                multipv,
            )
            fast_res["pass"] = "fast"
            if not closed:
                await websocket.send_json(fast_res)

            # Skip deep pass if a newer board position already arrived
            if request_event.is_set() or closed or time_limit <= 0.06:
                continue

            # Pass 2: deeper refined evaluation
            deep_res = await loop.run_in_executor(
                None,
                analyzer.evaluate_fen,
                fen,
                time_limit,
                None,
                multipv,
            )
            deep_res["pass"] = "deep"
            if not closed and not request_event.is_set():
                await websocket.send_json(deep_res)

    try:
        await asyncio.gather(reader_loop(), eval_loop())
    finally:
        analyzer.close()
