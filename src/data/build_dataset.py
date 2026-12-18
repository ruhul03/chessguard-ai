from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import random
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn
import pandas as pd
import requests

from src.config import (
    DEFAULT_ANALYSIS_TIME,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    find_stockfish_binary,
)
from src.engine.stockfish_analyzer import StockfishAnalyzer
from src.features.extractor import FEATURE_COLUMNS, extract_player_features

LICHESS_TOURNAMENTS_API = "https://lichess.org/api/tournament"


def fetch_lichess_pgns(
    target_games: int = 600,
    min_plies: int = 40,
    output_pgn: Path | None = None,
) -> list[str]:
    """Fetch diverse rated Standard PGNs across Elo tiers from finished Lichess Arena tournaments."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if output_pgn is None:
        output_pgn = RAW_DATA_DIR / "lichess_human_games.pgn"

    if output_pgn.exists():
        existing = _split_pgn_file(output_pgn, min_plies=min_plies)
        if len(existing) >= target_games:
            print(f"Using cached {len(existing)} human PGNs from {output_pgn}")
            return existing[:target_games]

    resp = requests.get(LICHESS_TOURNAMENTS_API, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    finished = data.get("finished", [])

    # Prefer Blitz, Rapid, Classical Standard rated arenas (avoid UltraBullet/Bullet noise)
    candidates = [
        t for t in finished
        if t.get("variant", {}).get("key") == "standard"
        and t.get("perf", {}).get("key") in {"blitz", "rapid", "classical"}
        and t.get("rated", True)
        and t.get("nbPlayers", 0) >= 15
    ]
    # Fallback to all standard arenas if fewer than 3 found
    if len(candidates) < 3:
        candidates = [
            t for t in finished
            if t.get("variant", {}).get("key") == "standard"
            and t.get("rated", True)
            and t.get("nbPlayers", 0) >= 15
        ]

    collected: list[str] = []
    seen_ids: set[str] = set()
    max_per_tournament = max(100, target_games // 4)

    for tourn in candidates:
        if len(collected) >= target_games:
            break
        tid = tourn["id"]
        tourn_count = 0
        url = f"https://lichess.org/api/tournament/{tid}/games"
        try:
            with requests.get(
                url,
                params={"clocks": "false", "evals": "false", "opening": "false"},
                headers={"Accept": "application/x-chess-pgn"},
                stream=True,
                timeout=30,
            ) as r:
                if r.status_code != 200:
                    continue
                buf: list[str] = []
                for raw_line in r.iter_lines(decode_unicode=True):
                    if raw_line is None:
                        continue
                    buf.append(raw_line)
                    # A blank line after moves signals end of one PGN game
                    if raw_line == "" and len(buf) > 2 and not buf[-2].startswith("["):
                        game = chess.pgn.read_game(io.StringIO("\n".join(buf)))
                        buf.clear()
                        if game is None:
                            continue
                        site = game.headers.get("Site", "")
                        if site in seen_ids:
                            continue
                        if game.headers.get("Variant", "Standard") != "Standard":
                            continue
                        plies = sum(1 for _ in game.mainline_moves())
                        if plies < min_plies:
                            continue
                        if not game.headers.get("WhiteElo", "").isdigit() or not game.headers.get("BlackElo", "").isdigit():
                            continue
                        seen_ids.add(site)
                        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
                        collected.append(game.accept(exporter))
                        tourn_count += 1
                        if len(collected) >= target_games or tourn_count >= max_per_tournament:
                            break
            print(f"Fetched tournament {tid} ({tourn.get('fullName', '')}): total={len(collected)}", flush=True)
        except Exception as exc:
            print(f"Skipping tournament {tid}: {exc}")

    output_pgn.write_text("\n\n".join(collected), encoding="utf-8")
    print(f"Saved {len(collected)} human PGNs to {output_pgn}")
    return collected


def _split_pgn_file(path: Path, min_plies: int = 40) -> list[str]:
    games: list[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            if sum(1 for _ in game.mainline_moves()) >= min_plies:
                exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
                games.append(game.accept(exporter))
    return games


def _configure_opponent_strength(engine: chess.engine.SimpleEngine, elo: int) -> None:
    """Configure Stockfish to play approximately at `elo` strength for the non-cheating side."""
    if elo >= 1320 and "UCI_LimitStrength" in engine.options:
        clamped = max(1320, min(2850, elo))
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": clamped})
    else:
        skill = max(0, min(20, int((elo - 600) / 100)))
        engine.configure({"UCI_LimitStrength": False, "Skill Level": skill})


def generate_cheating_pgn(
    seed_pgn: str,
    cheat_color: chess.Color,
    mode: str,
    rng: random.Random,
    sf_path: Path,
    max_plies: int = 110,
) -> str:
    """
    Create a legal engine-assisted game starting from the first 8-12 plies of `seed_pgn`.
    Modes:
      - 'full': cheater uses full-strength Stockfish on ~95% of moves after opening.
      - 'selective': cheater plays at their own Elo in calm positions, but switches to
        full-strength Stockfish on ~65% of middlegame/endgame moves & critical positions.
    """
    seed_game = chess.pgn.read_game(io.StringIO(seed_pgn))
    assert seed_game is not None
    white_elo = int(seed_game.headers.get("WhiteElo", "1500"))
    black_elo = int(seed_game.headers.get("BlackElo", "1500"))
    cheater_elo = white_elo if cheat_color == chess.WHITE else black_elo
    opp_elo = black_elo if cheat_color == chess.WHITE else white_elo

    board = seed_game.board()
    opening_plies = rng.randint(8, 14)
    seed_moves = list(seed_game.mainline_moves())
    for mv in seed_moves[:opening_plies]:
        board.push(mv)

    new_game = chess.pgn.Game()
    new_game.headers["Event"] = f"Simulated {mode} engine game"
    new_game.headers["Site"] = f"{seed_game.headers.get('Site', 'sim')}#{mode}"
    new_game.headers["White"] = seed_game.headers.get("White", "PlayerW")
    new_game.headers["Black"] = seed_game.headers.get("Black", "PlayerB")
    new_game.headers["WhiteElo"] = str(white_elo)
    new_game.headers["BlackElo"] = str(black_elo)

    node = new_game
    for mv in board.move_stack:
        node = node.add_variation(mv)

    with chess.engine.SimpleEngine.popen_uci(str(sf_path)) as strong_eng, \
         chess.engine.SimpleEngine.popen_uci(str(sf_path)) as weak_eng:
        strong_eng.configure({"Threads": 1, "Hash": 32, "Skill Level": 20})
        weak_eng.configure({"Threads": 1, "Hash": 32})

        while not board.is_game_over() and len(board.move_stack) < max_plies:
            turn = board.turn
            if turn == cheat_color:
                use_full_engine = (
                    rng.random() < 0.94 if mode == "full" else rng.random() < 0.62
                )
                if use_full_engine:
                    res = strong_eng.play(board, chess.engine.Limit(time=0.025))
                    chosen = res.move
                else:
                    _configure_opponent_strength(weak_eng, cheater_elo)
                    res = weak_eng.play(board, chess.engine.Limit(time=0.015))
                    chosen = res.move
            else:
                _configure_opponent_strength(weak_eng, opp_elo)
                res = weak_eng.play(board, chess.engine.Limit(time=0.015))
                chosen = res.move

            if chosen is None:
                break
            board.push(chosen)
            node = node.add_variation(chosen)

    new_game.headers["Result"] = board.result() if board.is_game_over() else "*"
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return new_game.accept(exporter)


def _process_single_sample(task: dict[str, Any]) -> dict[str, Any] | None:
    """Worker function: optionally generate cheating PGN, analyze with Stockfish, extract features."""
    sf_path = Path(task["sf_path"])
    sample_id = task["sample_id"]
    group_id = task["group_id"]
    label = task["label"]
    cheat_mode = task["cheat_mode"]
    target_color_str = task["color"]
    pgn_text = task["pgn"]
    analysis_time = task["analysis_time"]

    try:
        if label == 1:
            rng = random.Random(task["seed"])
            cheat_color = chess.WHITE if target_color_str == "white" else chess.BLACK
            pgn_text = generate_cheating_pgn(
                seed_pgn=pgn_text,
                cheat_color=cheat_color,
                mode=cheat_mode,
                rng=rng,
                sf_path=sf_path,
            )

        with StockfishAnalyzer(stockfish_path=sf_path, threads=1, hash_mb=32) as analyzer:
            analysis = analyzer.analyze_pgn(
                pgn_text,
                time_per_ply=analysis_time,
                depth=10,
                multipv=3,
                max_plies=110,
            )

        feats = extract_player_features(analysis, color=target_color_str)
        row: dict[str, Any] = {
            "sample_id": sample_id,
            "group_id": group_id,
            "label": label,
            "cheat_mode": cheat_mode,
            "color": target_color_str,
        }
        for col in FEATURE_COLUMNS:
            row[col] = feats[col]
        return row
    except Exception as exc:
        print(f"[warn] Failed sample {sample_id}: {exc}")
        return None


def build_dataset(
    num_human_games: int = 300,
    num_cheat_games: int = 300,
    analysis_time: float = DEFAULT_ANALYSIS_TIME,
    workers: int = 4,
    seed: int = 42,
) -> Path:
    """Build and cache the labeled tabular feature dataset in data/processed/features.csv."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = PROCESSED_DATA_DIR / "features.csv"
    sf_path = find_stockfish_binary()

    total_needed = num_human_games + num_cheat_games
    pgns = fetch_lichess_pgns(target_games=total_needed, min_plies=44)
    if len(pgns) < 40:
        raise RuntimeError(f"Only fetched {len(pgns)} PGNs; need more games.")

    rng = random.Random(seed)
    rng.shuffle(pgns)

    split_idx = min(num_human_games, len(pgns) // 2)
    human_pool = pgns[:split_idx]
    cheat_pool = pgns[split_idx : split_idx + num_cheat_games]

    tasks: list[dict[str, Any]] = []
    # Extract 1 random side per game (prevents paired opponent leakage in same game)
    for idx, pgn in enumerate(human_pool):
        color = "white" if idx % 2 == 0 else "black"
        tasks.append(
            {
                "sample_id": f"human_{idx:04d}",
                "group_id": f"game_h_{idx:04d}",
                "label": 0,
                "cheat_mode": "human",
                "color": color,
                "pgn": pgn,
                "analysis_time": analysis_time,
                "sf_path": str(sf_path),
                "seed": seed + idx,
            }
        )

    for idx, pgn in enumerate(cheat_pool):
        color = "white" if idx % 2 == 0 else "black"
        mode = "full" if idx % 2 == 0 else "selective"
        tasks.append(
            {
                "sample_id": f"cheat_{mode}_{idx:04d}",
                "group_id": f"game_c_{idx:04d}",
                "label": 1,
                "cheat_mode": mode,
                "color": color,
                "pgn": pgn,
                "analysis_time": analysis_time,
                "sf_path": str(sf_path),
                "seed": seed + 10000 + idx,
            }
        )

    print(f"Processing {len(tasks)} games ({len(human_pool)} human, {len(cheat_pool)} engine-assisted) with {workers} workers...")
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        for i, res in enumerate(executor.map(_process_single_sample, tasks), start=1):
            if res is not None:
                rows.append(res)
            if i % 25 == 0 or i == len(tasks):
                print(f"  Progress: {i}/{len(tasks)} completed ({len(rows)} valid rows)")

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    # Also save a few sample PGNs (1 human + 1 simulated full cheat) for quick GUI demos
    samples_path = PROCESSED_DATA_DIR / "sample_pgns.json"
    sample_cheat = generate_cheating_pgn(
        seed_pgn=cheat_pool[0],
        cheat_color=chess.WHITE,
        mode="full",
        rng=random.Random(seed),
        sf_path=sf_path,
    )
    samples = {
        "human_game": human_pool[0],
        "cheating_game": sample_cheat,
    }
    samples_path.write_text(json.dumps(samples, indent=2), encoding="utf-8")
    print(f"Saved dataset ({len(df)} rows) to {out_csv} and sample PGNs to {samples_path}")
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Build chess cheating detection dataset.")
    parser.add_argument("--human", type=int, default=250, help="Number of human games")
    parser.add_argument("--cheat", type=int, default=250, help="Number of engine-assisted games")
    parser.add_argument("--time", type=float, default=DEFAULT_ANALYSIS_TIME, help="Stockfish seconds per ply")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    args = parser.parse_args()
    build_dataset(
        num_human_games=args.human,
        num_cheat_games=args.cheat,
        analysis_time=args.time,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
