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

    collected: list[str] = []
    seen_ids: set[str] = set()
    players_pool: list[str] = []

    if output_pgn.exists():
        existing = _split_pgn_file(output_pgn, min_plies=min_plies)
        for pgn_str in existing:
            g = chess.pgn.read_game(io.StringIO(pgn_str))
            if g is None:
                continue
            site = g.headers.get("Site", "")
            if site and site in seen_ids:
                continue
            if site:
                seen_ids.add(site)
            collected.append(pgn_str)
            for k in ("White", "Black"):
                pl = g.headers.get(k, "")
                if pl and pl != "?":
                    players_pool.append(pl)
        if len(collected) >= target_games:
            print(f"Using cached {len(collected)} human PGNs from {output_pgn}", flush=True)
            return collected[:target_games]
        print(f"Seeded {len(collected)} existing PGNs; fetching {target_games - len(collected)} more...", flush=True)

    resp = requests.get(LICHESS_TOURNAMENTS_API, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    finished = data.get("finished", [])

    # Prefer Blitz, Rapid, Classical Standard rated arenas (avoid UltraBullet/Bullet noise)
    preferred = [
        t for t in finished
        if t.get("variant", {}).get("key") == "standard"
        and t.get("perf", {}).get("key") in {"blitz", "rapid", "classical"}
        and t.get("rated", True)
        and t.get("nbPlayers", 0) >= 15
    ]
    other_standard = [
        t for t in finished
        if t.get("variant", {}).get("key") == "standard"
        and t.get("rated", True)
        and t.get("nbPlayers", 0) >= 15
        and t not in preferred
    ]
    candidates = preferred + other_standard

    max_per_tournament = max(250, target_games // 5)

    def _consume_pgn_stream(url: str, params: dict[str, str], limit_count: int) -> int:
        added = 0
        with requests.get(
            url,
            params=params,
            headers={"Accept": "application/x-chess-pgn"},
            stream=True,
            timeout=30,
        ) as r:
            if r.status_code != 200:
                return 0
            buf: list[str] = []
            for raw_line in r.iter_lines(decode_unicode=True):
                if raw_line is None:
                    continue
                buf.append(raw_line)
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
                    for k in ("White", "Black"):
                        pl = game.headers.get(k, "")
                        if pl and pl != "?":
                            players_pool.append(pl)
                    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
                    collected.append(game.accept(exporter))
                    added += 1
                    if len(collected) >= target_games or added >= limit_count:
                        break
        return added

    for tourn in candidates:
        if len(collected) >= target_games:
            break
        tid = tourn["id"]
        try:
            _consume_pgn_stream(
                f"https://lichess.org/api/tournament/{tid}/games",
                {"clocks": "false", "evals": "false", "opening": "false"},
                max_per_tournament,
            )
            print(f"Fetched tournament {tid} ({tourn.get('fullName', '')}): total={len(collected)}", flush=True)
        except Exception as exc:
            print(f"Skipping tournament {tid}: {exc}", flush=True)

    # Top up from rated Blitz/Rapid/Classical games of players if tournaments weren't enough
    if len(collected) < target_games and players_pool:
        unique_players = list(dict.fromkeys(players_pool))
        random.Random(42).shuffle(unique_players)
        for username in unique_players:
            if len(collected) >= target_games:
                break
            try:
                _consume_pgn_stream(
                    f"https://lichess.org/api/games/user/{username}",
                    {
                        "max": "25",
                        "rated": "true",
                        "perfType": "blitz,rapid,classical",
                        "clocks": "false",
                        "evals": "false",
                        "opening": "false",
                    },
                    25,
                )
                if len(collected) % 100 < 25:
                    print(f"Player backfill ({username}): total={len(collected)}", flush=True)
            except Exception:
                continue

    output_pgn.write_text("\n\n".join(collected), encoding="utf-8")
    print(f"Saved {len(collected)} human PGNs to {output_pgn}", flush=True)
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

        losing_streak = 0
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

            # Simulate realistic resignation when losing badly after move 16
            if len(board.move_stack) >= 32 and not board.is_game_over():
                info = strong_eng.analyse(board, chess.engine.Limit(depth=6))
                cp_side = info["score"].pov(board.turn).score(mate_score=10000)
                if cp_side is not None and cp_side <= -650:
                    losing_streak += 1
                    if losing_streak >= 3:
                        break
                else:
                    losing_streak = 0

    new_game.headers["Result"] = board.result() if board.is_game_over() else "*"
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return new_game.accept(exporter)


def _process_single_sample(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Worker function: optionally generate cheating PGN, analyze with Stockfish, extract features."""
    sf_path = Path(task["sf_path"])
    sample_id = task["sample_id"]
    group_id = task["group_id"]
    label = task["label"]
    cheat_mode = task["cheat_mode"]
    target_color_str = task["color"]
    both_sides = bool(task.get("both_sides", False))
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
                depth=task.get("depth", 9),
                multipv=3,
                max_plies=110,
            )

        colors_to_extract = ["white", "black"] if (both_sides and label == 0) else [target_color_str]
        out_rows: list[dict[str, Any]] = []
        headers = analysis.get("headers", {})
        for col_str in colors_to_extract:
            feats = extract_player_features(analysis, color=col_str)
            p_name = str(headers.get("White" if col_str == "white" else "Black", "")).strip()
            row: dict[str, Any] = {
                "sample_id": f"{sample_id}_{col_str[0]}" if both_sides else sample_id,
                "group_id": group_id,
                "player_name": p_name,
                "player_group_id": f"{group_id}_{p_name.lower()}",
                "label": label,
                "cheat_mode": cheat_mode,
                "color": col_str,
                "num_eval_plies": feats["num_eval_plies"],
            }
            for col in FEATURE_COLUMNS:
                row[col] = feats[col]
            out_rows.append(row)
        return out_rows
    except Exception as exc:
        print(f"[warn] Failed sample {sample_id}: {exc}")
        return []


def build_dataset(
    num_human_games: int = 900,
    num_cheat_games: int = 900,
    analysis_time: float = 0.035,
    depth: int = 9,
    workers: int = 8,
    seed: int = 42,
) -> Path:
    """Build and cache the labeled tabular feature dataset in data/processed/features.csv."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = PROCESSED_DATA_DIR / "features.csv"
    ckpt_csv = PROCESSED_DATA_DIR / "features_checkpoint.csv"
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
                "depth": depth,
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
                "depth": depth,
                "sf_path": str(sf_path),
                "seed": seed + 10000 + idx,
            }
        )

    print(
        f"Processing {len(tasks)} games ({len(human_pool)} human, {len(cheat_pool)} engine-assisted) "
        f"with {workers} workers (depth={depth}, time={analysis_time}s)...",
        flush=True,
    )
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        for i, res_list in enumerate(executor.map(_process_single_sample, tasks), start=1):
            if res_list:
                rows.extend(res_list)
            if i % 50 == 0 or i == len(tasks):
                pd.DataFrame(rows).to_csv(ckpt_csv, index=False)
                print(f"  Progress: {i}/{len(tasks)} completed ({len(rows)} valid rows)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    if ckpt_csv.exists():
        ckpt_csv.unlink()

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
    print(f"Saved dataset ({len(df)} rows) to {out_csv} and sample PGNs to {samples_path}", flush=True)
    return out_csv


def expand_dataset(
    add_dual_human: int = 300,
    add_cheat: int = 600,
    analysis_time: float = 0.035,
    depth: int = 9,
    workers: int = 10,
    seed: int = 99,
) -> Path:
    """Incrementally expand existing data/processed/features.csv without recomputing existing rows."""
    out_csv = PROCESSED_DATA_DIR / "features.csv"
    if not out_csv.exists():
        return build_dataset(
            num_human_games=add_dual_human * 2,
            num_cheat_games=add_cheat,
            analysis_time=analysis_time,
            depth=depth,
            workers=workers,
            seed=seed,
        )

    existing_df = pd.read_csv(out_csv)
    sf_path = find_stockfish_binary()
    ckpt_csv = PROCESSED_DATA_DIR / "features_expand_checkpoint.csv"

    raw_pgn_path = RAW_DATA_DIR / "lichess_human_games.pgn"
    existing_raw_count = len(_split_pgn_file(raw_pgn_path, min_plies=44)) if raw_pgn_path.exists() else 0
    new_needed = add_dual_human + add_cheat
    total_target = existing_raw_count + new_needed

    all_pgns = fetch_lichess_pgns(target_games=total_target, min_plies=44)
    fresh_pgns = all_pgns[existing_raw_count:]
    if len(fresh_pgns) < new_needed:
        print(f"[warn] Requested {new_needed} fresh PGNs, got {len(fresh_pgns)}", flush=True)

    rng = random.Random(seed)
    rng.shuffle(fresh_pgns)

    h_count = min(add_dual_human, len(fresh_pgns) // 3)
    human_pool = fresh_pgns[:h_count]
    cheat_pool = fresh_pgns[h_count : h_count + add_cheat]

    tasks: list[dict[str, Any]] = []
    offset_h = int((existing_df["label"] == 0).sum())
    offset_c = int((existing_df["label"] == 1).sum())

    for idx, pgn in enumerate(human_pool):
        tasks.append(
            {
                "sample_id": f"human_{offset_h + idx:04d}",
                "group_id": f"game_h_{offset_h + idx:04d}",
                "label": 0,
                "cheat_mode": "human",
                "color": "white",
                "both_sides": True,
                "pgn": pgn,
                "analysis_time": analysis_time,
                "depth": depth,
                "sf_path": str(sf_path),
                "seed": seed + idx,
            }
        )

    for idx, pgn in enumerate(cheat_pool):
        color = "white" if idx % 2 == 0 else "black"
        mode = "full" if idx % 2 == 0 else "selective"
        tasks.append(
            {
                "sample_id": f"cheat_{mode}_{offset_c + idx:04d}",
                "group_id": f"game_c_{offset_c + idx:04d}",
                "label": 1,
                "cheat_mode": mode,
                "color": color,
                "both_sides": False,
                "pgn": pgn,
                "analysis_time": analysis_time,
                "depth": depth,
                "sf_path": str(sf_path),
                "seed": seed + 20000 + idx,
            }
        )

    print(
        f"Expanding existing {len(existing_df)} rows with {len(human_pool)} dual-side human games "
        f"(+{len(human_pool) * 2} rows) and {len(cheat_pool)} engine games (+{len(cheat_pool)} rows)...",
        flush=True,
    )
    new_rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        for i, res_list in enumerate(executor.map(_process_single_sample, tasks), start=1):
            if res_list:
                new_rows.extend(res_list)
            if i % 50 == 0 or i == len(tasks):
                pd.DataFrame(new_rows).to_csv(ckpt_csv, index=False)
                print(f"  Expand progress: {i}/{len(tasks)} tasks (+{len(new_rows)} rows)", flush=True)

    combined = pd.concat([existing_df, pd.DataFrame(new_rows)], ignore_index=True)
    combined.to_csv(out_csv, index=False)
    if ckpt_csv.exists():
        ckpt_csv.unlink()
    print(f"Expanded dataset saved: {len(combined)} total rows in {out_csv}", flush=True)
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Build chess cheating detection dataset.")
    parser.add_argument("--human", type=int, default=900, help="Number of human games")
    parser.add_argument("--cheat", type=int, default=900, help="Number of engine-assisted games")
    parser.add_argument("--time", type=float, default=0.035, help="Stockfish seconds per ply")
    parser.add_argument("--depth", type=int, default=9, help="Stockfish max depth per ply")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    parser.add_argument("--expand", action="store_true", help="Expand existing features.csv instead of rebuilding")
    parser.add_argument("--add-dual-human", type=int, default=300, help="Dual-side human games to add in --expand mode")
    parser.add_argument("--add-cheat", type=int, default=600, help="Engine-assisted games to add in --expand mode")
    args = parser.parse_args()
    if args.expand:
        expand_dataset(
            add_dual_human=args.add_dual_human,
            add_cheat=args.add_cheat,
            analysis_time=args.time,
            depth=args.depth,
            workers=args.workers,
        )
    else:
        build_dataset(
            num_human_games=args.human,
            num_cheat_games=args.cheat,
            analysis_time=args.time,
            depth=args.depth,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
