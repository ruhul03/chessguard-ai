from __future__ import annotations

import io
import random
from collections import Counter

import chess.pgn
import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.data.build_dataset import _split_pgn_file


def main() -> None:
    pgns = _split_pgn_file(RAW_DATA_DIR / "lichess_human_games.pgn", min_plies=44)
    print(f"Loaded {len(pgns)} raw PGNs")

    b1 = pgns[:1800]
    random.Random(42).shuffle(b1)
    h1, c1 = b1[:900], b1[900:1800]

    b2 = pgns[1800:2700]
    random.Random(99).shuffle(b2)
    h2, c2 = b2[:300], b2[300:900]

    b3 = pgns[2700:2964]
    random.Random(99).shuffle(b3)
    c3 = b3[:264]

    id_to_meta: dict[str, tuple[str, int]] = {}

    def register(sid: str, pgn: str, color: str) -> None:
        g = chess.pgn.read_game(io.StringIO(pgn))
        if g is None:
            return
        elo = int(g.headers["WhiteElo"] if color == "white" else g.headers["BlackElo"])
        name = g.headers["White" if color == "white" else "Black"].strip()
        id_to_meta[sid] = (name, elo)

    for i, p in enumerate(h1):
        register(f"human_{i:04d}", p, "white" if i % 2 == 0 else "black")
    for i, p in enumerate(c1):
        mode = "full" if i % 2 == 0 else "selective"
        register(f"cheat_{mode}_{i:04d}", p, "white" if i % 2 == 0 else "black")
    for i, p in enumerate(h2):
        register(f"human_{900 + i:04d}_w", p, "white")
        register(f"human_{900 + i:04d}_b", p, "black")
    for i, p in enumerate(c2):
        mode = "full" if i % 2 == 0 else "selective"
        register(f"cheat_{mode}_{900 + i:04d}", p, "white" if i % 2 == 0 else "black")
    for i, p in enumerate(c3):
        mode = "full" if i % 2 == 0 else "selective"
        register(f"cheat_{mode}_{1054 + i:04d}", p, "white" if i % 2 == 0 else "black")

    csv_path = PROCESSED_DATA_DIR / "features.csv"
    df = pd.read_csv(csv_path)

    matched = 0
    player_names: list[str] = []
    for _, row in df.iterrows():
        sid = str(row["sample_id"])
        meta = id_to_meta.get(sid)
        if meta is not None and int(row["player_elo"]) == meta[1]:
            matched += 1
            player_names.append(meta[0])
        else:
            player_names.append(f"unknown_{sid}")

    print(f"Matched exact player & Elo: {matched} / {len(df)}")
    df["player_name"] = player_names

    # Union-Find over (group_id, player_name) so neither game-mates nor repeat players leak
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return parent.setdefault(x, x)

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for _, row in df.iterrows():
        g_key = f"G:{row['group_id']}"
        p_key = f"P:{row['player_name'].lower()}"
        union(g_key, p_key)

    df["player_group_id"] = [find(f"G:{gid}") for gid in df["group_id"]]
    comp_sizes = Counter(df["player_group_id"])
    print("Unique player_group_ids:", len(comp_sizes), "Largest 5 groups:", comp_sizes.most_common(5))

    df.to_csv(csv_path, index=False)
    print(f"Updated {csv_path} with player_name and player_group_id")


if __name__ == "__main__":
    main()
