from __future__ import annotations

import threading

import chess
from fastapi.testclient import TestClient

from src.api.main import app
from src.engine.game_review import _format_cp_eval
from src.engine.stockfish_analyzer import StockfishAnalyzer
from src.features.extractor import FEATURE_COLUMNS, extract_player_features

OPERA_GAME_PGN = """[Event "Paris"]
[Site "Paris FRA"]
[White "Morphy, Paul"]
[Black "Duke Karl / Count Isouard"]
[WhiteElo "2400"]
[BlackElo "1700"]
[Result "1-0"]

1. e4 e5 2. Nf3 d6 3. d4 Bg4 4. dxe5 Bxf3 5. Qxf3 dxe5 6. Bc4 Nf6
7. Qb3 Qe7 8. Nc3 c6 9. Bg5 b5 10. Nxb5 cxb5 11. Bxb5+ Nbd7 12. O-O-O Rd8
13. Rxd7 Rxd7 14. Rd1 Qe6 15. Bxd7+ Nxd7 16. Qb8+ Nxb8 17. Rd8# 1-0
"""


def test_stockfish_evaluate_fen() -> None:
    cancel = threading.Event()
    cancel.set()
    with StockfishAnalyzer(threads=1, hash_mb=32) as sf:
        cancelled_res = sf.evaluate_fen(
            chess.STARTING_FEN, time_limit=0.1, multipv=3, cancel_event=cancel
        )
        assert cancelled_res is None

        active_cancel = threading.Event()
        res = sf.evaluate_fen(
            chess.STARTING_FEN, time_limit=0.05, multipv=3, cancel_event=active_cancel
        )
    assert res is not None
    assert res["turn"] == "white"
    assert len(res["lines"]) == 3
    wdl = res["wdl_white"]
    total = wdl["win"] + wdl["draw"] + wdl["loss"]
    assert 99.0 <= total <= 101.0


def test_analyze_pgn_and_extract_features() -> None:
    cancel = threading.Event()
    cancel.set()
    with StockfishAnalyzer(threads=1, hash_mb=32) as sf:
        cancelled_analysis = sf.analyze_pgn(OPERA_GAME_PGN, time_per_ply=0.04, cancel_event=cancel)
        assert cancelled_analysis["total_plies"] == 0
        analysis = sf.analyze_pgn(OPERA_GAME_PGN, time_per_ply=0.06, multipv=3)
    assert _format_cp_eval(10000.0) == "#"
    assert analysis["total_plies"] == 33
    feats_w = extract_player_features(analysis, color="white")
    feats_b = extract_player_features(analysis, color="black")
    for col in FEATURE_COLUMNS:
        assert col in feats_w
        assert col in feats_b
    assert feats_w["acpl"] < feats_b["acpl"]


def test_api_endpoints_and_websocket() -> None:
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["stockfish_available"] is True

    fen_res = client.post(
        "/api/evaluate-fen",
        json={"fen": chess.STARTING_FEN, "time_limit": 0.05, "multipv": 3},
    )
    assert fen_res.status_code == 200
    assert len(fen_res.json()["lines"]) == 3
    assert fen_res.json()["depth"] >= 1
    assert "nps" in fen_res.json()

    bot_res = client.post(
        "/api/play-bot-move",
        json={"fen": chess.STARTING_FEN, "elo": 1500, "time_limit": 0.06},
    )
    assert bot_res.status_code == 200
    assert bot_res.json()["move"]["uci"]

    pgn_res = client.post(
        "/api/analyze-pgn",
        json={"pgn": OPERA_GAME_PGN, "time_per_ply": 0.04},
    )
    assert pgn_res.status_code == 200
    body = pgn_res.json()
    assert body["total_plies"] == 33
    assert "white_report" in body and "black_report" in body
    assert body["white_report"]["verdict"]["loaded"] is True
    assert len(body["white_report"]["verdict"]["predictions"]) == 7
    assert body["white_report"]["verdict"]["monte_carlo"]["available"] is True
    assert body["white_report"]["verdict"]["kmeans_cluster"] is not None
    assert "accuracy_pct" in body["white_report"]["quality_summary"]
    assert "Best" in body["white_report"]["quality_summary"]["counts"]
    assert len(body["white_report"]["verdict"]["local_shap"]) >= 1
    assert "game_review" in body
    assert len(body["plies"][0]["top_lines"][0]["pv_san"]) >= 1

    review_res = client.post(
        "/api/review-game",
        json={"pgn": OPERA_GAME_PGN, "time_per_ply": 0.03},
    )
    assert review_res.status_code == 200
    review_body = review_res.json()
    assert review_body["total_plies"] == 33
    gr = review_body["game_review"]
    assert len(gr["ply_reviews"]) == 33
    assert gr["white"]["accuracy_pct"] > gr["black"]["accuracy_pct"]
    assert gr["white"]["estimated_rating"] > gr["black"]["estimated_rating"]
    assert "Brilliant" in gr["white"]["counts"] and "Miss" in gr["white"]["counts"]
    assert len(gr["key_moments"]) >= 1

    with client.websocket_connect("/ws/review-game") as ws_rev:
        ws_rev.send_json({"pgn": OPERA_GAME_PGN, "time_per_ply": 0.02})
        rev_events = []
        while True:
            ev = ws_rev.receive_json()
            rev_events.append(ev)
            if ev.get("type") in ("complete", "error"):
                break
        assert any(e.get("type") == "progress" for e in rev_events)
        assert rev_events[-1]["type"] == "complete"
        assert "game_review" in rev_events[-1]["result"]

    score_res = client.post(
        "/api/score-plies",
        json={
            "headers": review_body["headers"],
            "total_plies": review_body["total_plies"],
            "plies": review_body["plies"],
        },
    )
    assert score_res.status_code == 200
    assert len(score_res.json()["white_report"]["verdict"]["predictions"]) == 7
    assert "game_review" in score_res.json()

    batch_res = client.post(
        "/api/analyze-batch-pgn",
        json={
            "pgn_batch": OPERA_GAME_PGN + "\n\n" + OPERA_GAME_PGN,
            "target_player": "Morphy, Paul",
            "time_per_ply": 0.02,
            "max_games": 2,
        },
    )
    assert batch_res.status_code == 200
    assert batch_res.json()["games_analyzed"] == 2
    assert batch_res.json()["target_player"] == "Morphy, Paul"

    with client.websocket_connect("/ws/analyze-batch-pgn") as ws_batch:
        ws_batch.send_json(
            {
                "pgn_batch": OPERA_GAME_PGN + "\n\n" + OPERA_GAME_PGN,
                "target_player": "Morphy, Paul",
                "time_per_ply": 0.02,
                "max_games": 2,
            }
        )
        b_events = []
        while True:
            ev = ws_batch.receive_json()
            b_events.append(ev)
            if ev.get("type") in ("complete", "error"):
                break
        assert any(e.get("type") == "progress" for e in b_events)
        assert b_events[-1]["type"] == "complete"
        assert b_events[-1]["result"]["games_analyzed"] == 2

    metrics_res = client.get("/api/model-metrics")
    assert metrics_res.status_code == 200
    assert len(metrics_res.json()["models"]) == 7
    assert "unsupervised_kmeans" in metrics_res.json()
    assert len(metrics_res.json()["threshold_analysis"]) >= 4

    samples_res = client.get("/api/sample-pgns")
    assert samples_res.status_code == 200
    assert "human_game" in samples_res.json()
    assert "selective_cheating_game" in samples_res.json()

    bad_lichess = client.post("/api/fetch-lichess-game", json={"url_or_id": "not-a-valid-game"})
    assert bad_lichess.status_code == 400
    bad_lichess_path = client.post(
        "/api/fetch-lichess-game",
        json={"url_or_id": "https://lichess.org/training/12345"},
    )
    assert bad_lichess_path.status_code == 400

    with client.websocket_connect("/ws/analyze-pgn") as ws_pgn:
        ws_pgn.send_json({"pgn": OPERA_GAME_PGN, "time_per_ply": 0.02})
        events = []
        while True:
            ev = ws_pgn.receive_json()
            events.append(ev)
            if ev.get("type") in ("complete", "error"):
                break
        assert any(e.get("type") == "progress" for e in events)
        assert events[-1]["type"] == "complete"
        assert len(events[-1]["result"]["white_report"]["verdict"]["predictions"]) == 7

    with client.websocket_connect("/ws/live-analysis") as ws:
        ws.send_json({"fen": chess.STARTING_FEN, "multipv": 3, "time_limit": 0.05})
        msg = ws.receive_json()
        assert "wdl_white" in msg
        assert len(msg["lines"]) == 3
