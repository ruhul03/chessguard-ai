from __future__ import annotations

import asyncio
import atexit
import hashlib
import io
import json
import math
import random
import re
import threading
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Callable

import chess
import chess.engine
import chess.pgn
import requests
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    LIVE_ANALYSIS_TIME,
    PLOTS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    find_stockfish_binary,
)
from src.engine.game_review import build_game_review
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


@app.middleware("http")
async def _static_cache_headers(request: Any, call_next: Callable[[Any], Any]) -> Any:
    response = await call_next(request)
    path = request.url.path
    if path in ("/", "/index.html"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    elif path.startswith("/assets/"):
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    elif path.startswith("/sounds/") or path in ("/favicon.svg", "/favicon.ico"):
        response.headers["Cache-Control"] = "public, max-age=86400"
    return response

if PLOTS_DIR.exists():
    app.mount("/api/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")

model_suite = CheatingModelSuite()
engine_executor = ThreadPoolExecutor(max_workers=2)
live_executor = ThreadPoolExecutor(max_workers=4)

_bot_engine_lock = threading.Lock()
_bot_engine: chess.engine.SimpleEngine | None = None
_fen_eval_lock = threading.Lock()
_fen_analyzer: StockfishAnalyzer | None = None
_pgn_cache_lock = threading.Lock()
_pgn_analysis_cache: OrderedDict[tuple[str, float, int], dict[str, Any]] = OrderedDict()
_PGN_CACHE_MAX = 20


def _shutdown_engines() -> None:
    global _bot_engine, _fen_analyzer
    with _bot_engine_lock:
        if _bot_engine is not None:
            try:
                _bot_engine.quit()
            except Exception:
                pass
            _bot_engine = None
    with _fen_eval_lock:
        if _fen_analyzer is not None:
            _fen_analyzer.close()
            _fen_analyzer = None


atexit.register(_shutdown_engines)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    _shutdown_engines()
    engine_executor.shutdown(wait=False)
    live_executor.shutdown(wait=False)


app.router.lifespan_context = lifespan


class AnalyzePGNRequest(BaseModel):
    pgn: str = Field(..., min_length=5)
    time_per_ply: float = Field(default=0.04, ge=0.01, le=0.5)


class ScorePliesRequest(BaseModel):
    headers: dict[str, Any] = Field(default_factory=dict)
    total_plies: int = Field(default=0, ge=0)
    plies: list[dict[str, Any]] = Field(..., min_length=1)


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


class AnalyzeBatchPGNRequest(BaseModel):
    pgn_batch: str = Field(..., min_length=10)
    target_player: str | None = None
    time_per_ply: float = Field(default=0.03, ge=0.01, le=0.25)
    max_games: int = Field(default=8, ge=1, le=12)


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
    m = re.match(
        r"^(?:https?://)?(?:www\.)?lichess\.org/(?:game/export/)?"
        r"(?!(?:training|analysis|practice|variants|patterns|tutorial|streamer)(?:[/?#]|$))"
        r"([A-Za-z0-9]{8})(?:[A-Za-z0-9]{4})?(?:/(?:white|black))?(?:[?#].*)?$",
        raw,
    ) or re.match(r"^([A-Za-z0-9]{8})$", raw)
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

    if resp.status_code == 429:
        raise HTTPException(
            status_code=429,
            detail="Lichess rate limit reached. Please wait a moment and try again.",
        )
    if resp.status_code >= 500:
        raise HTTPException(
            status_code=502,
            detail=f"Lichess server returned status {resp.status_code}.",
        )
    if resp.status_code != 200 or not resp.text.strip():
        raise HTTPException(
            status_code=404,
            detail=f"Lichess game '{game_id}' not found (status {resp.status_code}).",
        )
    return {"game_id": game_id, "pgn": resp.text}


def _run_fen_eval(fen: str, time_limit: float, multipv: int) -> dict[str, Any]:
    global _fen_analyzer
    with _fen_eval_lock:
        if _fen_analyzer is None:
            _fen_analyzer = StockfishAnalyzer(threads=2, hash_mb=64)
        try:
            return _fen_analyzer.evaluate_fen(fen=fen, time_limit=time_limit, multipv=multipv)
        except Exception:
            _fen_analyzer.close()
            _fen_analyzer = StockfishAnalyzer(threads=2, hash_mb=64)
            return _fen_analyzer.evaluate_fen(fen=fen, time_limit=time_limit, multipv=multipv)


@app.post("/api/evaluate-fen")
async def evaluate_fen(req: EvaluateFENRequest) -> dict[str, Any]:
    try:
        chess.Board(req.fen)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}") from exc

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        live_executor, _run_fen_eval, req.fen, req.time_limit, req.multipv
    )


def _compute_side_quality_summary(plies: list[dict[str, Any]], color: str) -> dict[str, Any]:
    side_plies = [p for p in plies if p.get("color") == color]
    counts = {
        "Best": 0,
        "Excellent": 0,
        "Good": 0,
        "Inaccuracy": 0,
        "Mistake": 0,
        "Blunder": 0,
    }
    if not side_plies:
        return {"accuracy_pct": 0.0, "counts": counts}

    move_accs: list[float] = []
    for p in side_plies:
        q = str(p.get("quality", "Good"))
        if q in counts:
            counts[q] += 1
        wpl = max(0.0, float(p.get("win_prob_loss", 0.0)))
        acc = 103.1668 * math.exp(-4.354 * wpl) - 3.1669
        move_accs.append(max(0.0, min(100.0, acc)))

    return {
        "accuracy_pct": round(sum(move_accs) / len(move_accs), 1),
        "counts": counts,
    }


def _get_or_analyze_pgn(
    pgn: str,
    time_per_ply: float,
    max_plies: int = 180,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Return cached Stockfish ply analysis or evaluate via StockfishAnalyzer and cache it."""
    norm = pgn.strip()
    cache_key = (hashlib.sha256(norm.encode("utf-8")).hexdigest(), round(time_per_ply, 3), max_plies)
    with _pgn_cache_lock:
        cached = _pgn_analysis_cache.get(cache_key)
        if cached is not None:
            _pgn_analysis_cache.move_to_end(cache_key)
            if on_progress is not None and cached["plies"]:
                last = cached["plies"][-1]
                on_progress(cached["total_plies"], cached["total_plies"], str(last.get("san", "")))
            return cached

    with StockfishAnalyzer(threads=2, hash_mb=64) as analyzer:
        analysis = analyzer.analyze_pgn(
            pgn_text=norm,
            time_per_ply=time_per_ply,
            multipv=3,
            max_plies=max_plies,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

    if cancel_event is None or not cancel_event.is_set():
        with _pgn_cache_lock:
            _pgn_analysis_cache[cache_key] = analysis
            _pgn_analysis_cache.move_to_end(cache_key)
            while len(_pgn_analysis_cache) > _PGN_CACHE_MAX:
                _pgn_analysis_cache.popitem(last=False)
    return analysis


def _score_analyzed_game(analysis: dict[str, Any]) -> dict[str, Any]:
    """Score pre-evaluated plies with all 7 ML models, K-Means, Monte Carlo, and Game Review."""
    model_suite.reload_if_needed()
    reports: dict[str, Any] = {}
    for side in ("white", "black"):
        try:
            feats = extract_player_features(analysis, color=side)
            verdict = model_suite.predict_player(feats)
            q_summary = _compute_side_quality_summary(analysis["plies"], side)
            reports[side] = {
                "features": feats,
                "verdict": verdict,
                "quality_summary": q_summary,
            }
        except ValueError as exc:
            reports[side] = {"error": str(exc)}

    return {
        "headers": analysis.get("headers", {}),
        "total_plies": analysis.get("total_plies") or len(analysis.get("plies", [])),
        "plies": analysis["plies"],
        "white_report": reports.get("white"),
        "black_report": reports.get("black"),
        "game_review": build_game_review(analysis),
    }


def _run_pgn_analysis(
    pgn: str,
    time_per_ply: float,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    analysis = _get_or_analyze_pgn(
        pgn,
        time_per_ply=time_per_ply,
        max_plies=180,
        on_progress=on_progress,
        cancel_event=cancel_event,
    )
    return _score_analyzed_game(analysis)


def _run_game_review(
    pgn: str,
    time_per_ply: float,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run Stockfish ply evaluation and produce a Chess.com-style Game Review payload."""
    analysis = _get_or_analyze_pgn(
        pgn,
        time_per_ply=time_per_ply,
        max_plies=220,
        on_progress=on_progress,
        cancel_event=cancel_event,
    )
    return {
        "headers": analysis["headers"],
        "total_plies": analysis["total_plies"],
        "plies": analysis["plies"],
        "game_review": build_game_review(analysis),
    }


def _run_batch_pgn_audit(
    pgn_batch: str,
    target_player: str | None,
    time_per_ply: float,
    max_games: int,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    pgn_io = io.StringIO(pgn_batch)
    parsed_games: list[tuple[chess.pgn.Game, str]] = []
    player_counts: Counter[str] = Counter()

    while len(parsed_games) < 30:
        g = chess.pgn.read_game(pgn_io)
        if g is None:
            break
        if sum(1 for _ in g.mainline_moves()) < 10:
            continue
        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
        pgn_str = g.accept(exporter)
        parsed_games.append((g, pgn_str))
        w = g.headers.get("White", "").strip()
        b = g.headers.get("Black", "").strip()
        if w and w != "?":
            player_counts[w] += 1
        if b and b != "?":
            player_counts[b] += 1

    if not parsed_games:
        raise ValueError("No valid chess games (>= 10 plies) found in batch PGN.")

    chosen_player = (target_player or "").strip()
    if not chosen_player and player_counts:
        chosen_player = player_counts.most_common(1)[0][0]

    selected: list[tuple[str, str, str, str]] = []
    for idx, (g, pgn_str) in enumerate(parsed_games, start=1):
        w = g.headers.get("White", "White").strip()
        b = g.headers.get("Black", "Black").strip()
        if chosen_player:
            if w.lower() == chosen_player.lower():
                selected.append((f"Game {idx}", "white", f"{w} vs {b}", pgn_str))
            elif b.lower() == chosen_player.lower():
                selected.append((f"Game {idx}", "black", f"{w} vs {b}", pgn_str))
        else:
            selected.append((f"Game {idx}", "white", f"{w} vs {b}", pgn_str))
        if len(selected) >= max_games:
            break

    if not selected:
        raise ValueError(f"No games found for player '{chosen_player}'.")

    model_suite.reload_if_needed()
    game_rows: list[dict[str, Any]] = []
    total_selected = len(selected)
    with StockfishAnalyzer(threads=2, hash_mb=64) as analyzer:
        for game_idx, (label, side, matchup, pgn_str) in enumerate(selected, start=1):
            if cancel_event is not None and cancel_event.is_set():
                break
            analysis = analyzer.analyze_pgn(
                pgn_text=pgn_str,
                time_per_ply=time_per_ply,
                multipv=3,
                max_plies=150,
                cancel_event=cancel_event,
            )
            if cancel_event is not None and cancel_event.is_set():
                break
            if on_progress is not None:
                on_progress(game_idx, total_selected, matchup)
            feats = extract_player_features(analysis, color=side)
            verdict = model_suite.predict_player(feats)
            q_summary = _compute_side_quality_summary(analysis["plies"], side)
            game_rows.append(
                {
                    "label": label,
                    "matchup": matchup,
                    "side": side,
                    "elo": feats["player_elo"],
                    "plies": feats["num_eval_plies"],
                    "acpl": feats["acpl"],
                    "top1_match_rate": feats["top1_match_rate"],
                    "accuracy_pct": q_summary["accuracy_pct"],
                    "primary_cheat_probability": verdict.get("primary_cheat_probability", 0.0),
                    "ensemble_cheat_probability": verdict.get("ensemble_cheat_probability", 0.0),
                    "risk_level": verdict.get("risk_level", "Unknown"),
                    "monte_carlo_p": verdict.get("monte_carlo", {}).get("joint_p_value"),
                }
            )

    n = len(game_rows)
    mean_xgb = sum(r["primary_cheat_probability"] for r in game_rows) / n
    mean_ens = sum(r["ensemble_cheat_probability"] for r in game_rows) / n
    mean_acpl = sum(r["acpl"] for r in game_rows) / n
    mean_acc = sum(r["accuracy_pct"] for r in game_rows) / n
    mean_top1 = sum(r["top1_match_rate"] for r in game_rows) / n
    flagged_count = sum(1 for r in game_rows if r["primary_cheat_probability"] >= 50.0)

    if mean_xgb >= 70.0 or (flagged_count >= max(2, math.ceil(n * 0.6)) and mean_xgb >= 55.0):
        agg_verdict = "High Multi-Game Suspicion"
    elif mean_xgb >= 45.0 or flagged_count >= 1:
        agg_verdict = "Moderate / Review Recommended"
    else:
        agg_verdict = "Consistent with Human Play"

    return {
        "target_player": chosen_player or "White",
        "games_analyzed": n,
        "summary": {
            "mean_xgb_cheat_prob": round(mean_xgb, 2),
            "mean_ensemble_cheat_prob": round(mean_ens, 2),
            "mean_acpl": round(mean_acpl, 2),
            "mean_accuracy_pct": round(mean_acc, 1),
            "mean_top1_match_rate": round(mean_top1, 4),
            "flagged_games": flagged_count,
            "aggregated_verdict": agg_verdict,
        },
        "games": game_rows,
    }


@app.post("/api/analyze-batch-pgn")
async def analyze_batch_pgn(req: AnalyzeBatchPGNRequest) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(
            engine_executor,
            _run_batch_pgn_audit,
            req.pgn_batch,
            req.target_player,
            req.time_per_ply,
            req.max_games,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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
    global _bot_engine
    board = chess.Board(fen)
    if board.is_game_over():
        return {"is_game_over": True, "fen": fen, "move": None}

    with _bot_engine_lock:
        for attempt in range(2):
            try:
                if _bot_engine is None:
                    sf_path = find_stockfish_binary()
                    _bot_engine = chess.engine.SimpleEngine.popen_uci(str(sf_path))
                if elo >= 1320 and "UCI_LimitStrength" in _bot_engine.options:
                    _bot_engine.configure(
                        {"Threads": 1, "UCI_LimitStrength": True, "UCI_Elo": min(2850, elo)}
                    )
                else:
                    skill = max(0, min(20, int((elo - 600) / 100)))
                    _bot_engine.configure(
                        {"Threads": 1, "UCI_LimitStrength": False, "Skill Level": skill}
                    )
                res = _bot_engine.play(board, chess.engine.Limit(time=time_limit))
                break
            except Exception:
                if _bot_engine is not None:
                    try:
                        _bot_engine.quit()
                    except Exception:
                        pass
                    _bot_engine = None
                if attempt == 1:
                    raise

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


@app.post("/api/score-plies")
async def score_plies(req: ScorePliesRequest) -> dict[str, Any]:
    """Run ML cheating detection + review scoring on pre-evaluated Stockfish plies without re-running Stockfish."""
    analysis = {
        "headers": req.headers,
        "total_plies": req.total_plies or len(req.plies),
        "plies": req.plies,
    }
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(engine_executor, _score_analyzed_game, analysis)


@app.post("/api/review-game")
async def review_game(req: AnalyzePGNRequest) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(
            engine_executor, _run_game_review, req.pgn, req.time_per_ply
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/play-bot-move")
async def play_bot_move(req: BotMoveRequest) -> dict[str, Any]:
    try:
        chess.Board(req.fen)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}") from exc

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        live_executor, _play_bot_move_sync, req.fen, req.elo, req.time_limit
    )


def _safe_ws_send_threadsafe(
    websocket: WebSocket,
    loop: asyncio.AbstractEventLoop,
    disconnected: threading.Event,
    payload: dict[str, Any],
) -> None:
    if disconnected.is_set():
        return
    fut = asyncio.run_coroutine_threadsafe(websocket.send_json(payload), loop)

    def _consume_exc(done_fut: Any) -> None:
        try:
            done_fut.result()
        except Exception:
            disconnected.set()

    fut.add_done_callback(_consume_exc)


async def _watch_ws_disconnect(websocket: WebSocket, disconnected: threading.Event) -> None:
    """Set `disconnected` immediately if the WebSocket client closes before worker finishes."""
    try:
        while not disconnected.is_set():
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                disconnected.set()
                break
    except WebSocketDisconnect:
        disconnected.set()
    except Exception:
        pass


async def _handle_pgn_websocket(
    websocket: WebSocket,
    worker_fn: Callable[
        [str, float, Callable[[int, int, str], None], threading.Event], dict[str, Any]
    ],
) -> None:
    """Shared WebSocket handler streaming ply-by-ply progress for PGN analysis or Game Review."""
    await websocket.accept()
    disconnected = threading.Event()
    watcher_task: asyncio.Task[None] | None = None
    try:
        req = await websocket.receive_json()
        pgn = str(req.get("pgn", ""))
        time_per_ply = max(0.01, min(0.5, float(req.get("time_per_ply", 0.04))))
        if len(pgn.strip()) < 5:
            await websocket.send_json({"type": "error", "detail": "PGN text is empty."})
            return

        loop = asyncio.get_running_loop()
        watcher_task = asyncio.create_task(_watch_ws_disconnect(websocket, disconnected))

        def progress_cb(ply: int, total: int, san: str) -> None:
            _safe_ws_send_threadsafe(
                websocket,
                loop,
                disconnected,
                {"type": "progress", "ply": ply, "total_plies": total, "san": san},
            )

        result = await loop.run_in_executor(
            engine_executor, worker_fn, pgn, time_per_ply, progress_cb, disconnected
        )
        if not disconnected.is_set():
            await websocket.send_json({"type": "complete", "result": result})
    except WebSocketDisconnect:
        disconnected.set()
    except ValueError as exc:
        if not disconnected.is_set():
            try:
                await websocket.send_json({"type": "error", "detail": str(exc)})
            except Exception:
                pass
    except Exception as exc:
        if not disconnected.is_set():
            try:
                await websocket.send_json({"type": "error", "detail": f"Analysis error: {exc}"})
            except Exception:
                pass
    finally:
        disconnected.set()
        if watcher_task is not None and not watcher_task.done():
            watcher_task.cancel()


@app.websocket("/ws/analyze-pgn")
async def ws_analyze_pgn(websocket: WebSocket) -> None:
    """Analyze a PGN while streaming ply-by-ply cheating forensics + review over WebSocket."""
    await _handle_pgn_websocket(websocket, _run_pgn_analysis)


@app.websocket("/ws/review-game")
async def ws_review_game(websocket: WebSocket) -> None:
    """Stream ply-by-ply Chess.com-style Game Review analysis over WebSocket."""
    await _handle_pgn_websocket(websocket, _run_game_review)


@app.websocket("/ws/analyze-batch-pgn")
async def ws_analyze_batch_pgn(websocket: WebSocket) -> None:
    """Stream game-by-game multi-game PGN cheating audit progress over WebSocket."""
    await websocket.accept()
    disconnected = threading.Event()
    watcher_task: asyncio.Task[None] | None = None
    try:
        req = await websocket.receive_json()
        pgn_batch = str(req.get("pgn_batch", ""))
        target_player = req.get("target_player")
        time_per_ply = max(0.01, min(0.25, float(req.get("time_per_ply", 0.03))))
        max_games = max(1, min(12, int(req.get("max_games", 8))))
        if len(pgn_batch.strip()) < 10:
            await websocket.send_json({"type": "error", "detail": "Batch PGN text is too short."})
            return

        loop = asyncio.get_running_loop()
        watcher_task = asyncio.create_task(_watch_ws_disconnect(websocket, disconnected))

        def progress_cb(game_idx: int, total_games: int, matchup: str) -> None:
            _safe_ws_send_threadsafe(
                websocket,
                loop,
                disconnected,
                {
                    "type": "progress",
                    "game_idx": game_idx,
                    "total_games": total_games,
                    "matchup": matchup,
                },
            )

        result = await loop.run_in_executor(
            engine_executor,
            _run_batch_pgn_audit,
            pgn_batch,
            target_player,
            time_per_ply,
            max_games,
            progress_cb,
            disconnected,
        )
        if not disconnected.is_set():
            await websocket.send_json({"type": "complete", "result": result})
    except WebSocketDisconnect:
        disconnected.set()
    except ValueError as exc:
        if not disconnected.is_set():
            try:
                await websocket.send_json({"type": "error", "detail": str(exc)})
            except Exception:
                pass
    except Exception as exc:
        if not disconnected.is_set():
            try:
                await websocket.send_json({"type": "error", "detail": f"Batch audit error: {exc}"})
            except Exception:
                pass
    finally:
        disconnected.set()
        if watcher_task is not None and not watcher_task.done():
            watcher_task.cancel()


@app.websocket("/ws/live-analysis")
async def ws_live_analysis(websocket: WebSocket) -> None:
    """
    Persistent WebSocket for real-time Chess.com-style suggestions & WDL eval bar.
    Keeps one warm Stockfish instance per connection and cancels stale searches immediately.
    """
    await websocket.accept()
    analyzer = StockfishAnalyzer(threads=2, hash_mb=64)
    latest_request: dict[str, Any] | None = None
    request_event = asyncio.Event()
    current_cancel = threading.Event()
    closed = False

    async def reader_loop() -> None:
        nonlocal latest_request, closed
        try:
            while True:
                data = await websocket.receive_json()
                latest_request = data
                current_cancel.set()
                request_event.set()
        except WebSocketDisconnect:
            closed = True
            current_cancel.set()
            request_event.set()
        except Exception:
            closed = True
            current_cancel.set()
            request_event.set()

    async def eval_loop() -> None:
        nonlocal latest_request, closed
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
            multipv = max(1, min(5, int(req.get("multipv", 3))))
            time_limit = max(0.02, min(2.0, float(req.get("time_limit", LIVE_ANALYSIS_TIME))))

            try:
                chess.Board(fen)
            except ValueError:
                try:
                    await websocket.send_json({"error": "Invalid FEN", "fen": fen})
                except (WebSocketDisconnect, RuntimeError):
                    closed = True
                    break
                continue

            current_cancel.clear()

            # Pass 1: quick snappy preview (0.05s) so UI updates immediately
            fast_res = await loop.run_in_executor(
                live_executor,
                analyzer.evaluate_fen,
                fen,
                min(0.05, time_limit),
                None,
                multipv,
                current_cancel,
            )
            if (
                fast_res is None
                or closed
                or current_cancel.is_set()
                or request_event.is_set()
                or req is not latest_request
            ):
                continue
            fast_res["pass"] = "fast"
            try:
                await websocket.send_json(fast_res)
            except (WebSocketDisconnect, RuntimeError):
                closed = True
                break

            # Skip deep pass if a newer board position already arrived
            if (
                request_event.is_set()
                or current_cancel.is_set()
                or closed
                or time_limit <= 0.06
                or req is not latest_request
            ):
                continue

            # Pass 2: deeper refined interruptible evaluation
            deep_res = await loop.run_in_executor(
                live_executor,
                analyzer.evaluate_fen,
                fen,
                time_limit,
                None,
                multipv,
                current_cancel,
            )
            if (
                deep_res is not None
                and not closed
                and not current_cancel.is_set()
                and not request_event.is_set()
                and req is latest_request
            ):
                deep_res["pass"] = "deep"
                try:
                    await websocket.send_json(deep_res)
                except (WebSocketDisconnect, RuntimeError):
                    closed = True
                    break

    try:
        await asyncio.gather(reader_loop(), eval_loop())
    finally:
        analyzer.close()


FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
