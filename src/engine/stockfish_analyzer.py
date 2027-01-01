from __future__ import annotations

import io
import math
import re
import threading
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable

import chess
import chess.engine
import chess.pgn

from src.config import MAX_CPL_CAP, find_stockfish_binary

CLK_PATTERN = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")


def score_to_cp(score: chess.engine.PovScore, color: chess.Color) -> float:
    """Convert a PovScore to centipawns from `color`'s perspective (capped for mates)."""
    pov = score.pov(color)
    if pov.is_mate():
        mate_moves = pov.mate()
        if mate_moves is None:
            return 0.0
        sign = 1.0 if mate_moves > 0 else -1.0
        # Smooth large score for mate-in-N so shorter mates rank higher
        return sign * (10000.0 - min(abs(mate_moves), 50) * 100.0)
    cp = pov.score()
    return float(cp) if cp is not None else 0.0


def cp_to_win_prob(cp: float) -> float:
    """Lichess/Stockfish standard logistic conversion from centipawns to win probability [0, 1]."""
    clamped = max(-4000.0, min(4000.0, cp))
    return 1.0 / (1.0 + math.exp(-0.00368208 * clamped))


def extract_wdl(info: dict[str, Any], color: chess.Color) -> tuple[float, float, float]:
    """Return (win_pct, draw_pct, loss_pct) in [0, 100] from `color`'s perspective."""
    wdl = info.get("wdl")
    if wdl is not None:
        pov_wdl = wdl.pov(color)
        total = max(1, pov_wdl.wins + pov_wdl.draws + pov_wdl.losses)
        return (
            round(100.0 * pov_wdl.wins / total, 2),
            round(100.0 * pov_wdl.draws / total, 2),
            round(100.0 * pov_wdl.losses / total, 2),
        )
    score = info.get("score")
    if score is not None:
        wp = cp_to_win_prob(score_to_cp(score, color))
        return (round(wp * 100.0, 2), 0.0, round((1.0 - wp) * 100.0, 2))
    return (33.3, 33.4, 33.3)


def classify_move_quality(win_prob_loss: float, is_top1: bool) -> str:
    """Classify move quality similar to Chess.com based on expected win probability loss."""
    if is_top1 or win_prob_loss <= 0.005:
        return "Best"
    if win_prob_loss <= 0.02:
        return "Excellent"
    if win_prob_loss <= 0.05:
        return "Good"
    if win_prob_loss <= 0.10:
        return "Inaccuracy"
    if win_prob_loss <= 0.20:
        return "Mistake"
    return "Blunder"


def parse_clock_seconds(comment: str) -> float | None:
    """Parse [%clk H:MM:SS] PGN comment into total remaining seconds."""
    if not comment:
        return None
    match = CLK_PATTERN.search(comment)
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600.0 + int(minutes) * 60.0 + float(seconds)


@dataclass
class EngineLine:
    rank: int
    uci: str
    san: str
    cp_white: float
    mate_white: int | None
    win_pct_white: float
    draw_pct: float
    loss_pct_white: float
    pv_san: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PlyAnalysis:
    ply: int
    move_number: int
    color: str  # "white" or "black"
    san: str
    uci: str
    fen_before: str
    fen_after: str
    best_move_uci: str
    best_move_san: str
    eval_before_cp_white: float
    eval_after_cp_white: float
    cpl: float
    win_prob_before: float
    win_prob_after: float
    win_prob_loss: float
    wdl_after_white: tuple[float, float, float]
    is_top1: bool
    is_top2: bool
    is_top3: bool
    eval_gap_top1_top2: float
    quality: str
    clock_seconds: float | None
    move_time_seconds: float | None
    top_lines: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StockfishAnalyzer:
    """Reusable Stockfish UCI wrapper for position evaluation and full-game PGN analysis."""

    def __init__(
        self,
        stockfish_path: Path | str | None = None,
        threads: int = 2,
        hash_mb: int = 64,
    ) -> None:
        self.stockfish_path = Path(stockfish_path) if stockfish_path else find_stockfish_binary()
        self.threads = threads
        self.hash_mb = hash_mb
        self._engine: chess.engine.SimpleEngine | None = None

    def __enter__(self) -> StockfishAnalyzer:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def open(self) -> None:
        if self._engine is None:
            self._engine = chess.engine.SimpleEngine.popen_uci(str(self.stockfish_path))
            config: dict[str, Any] = {"Threads": self.threads, "Hash": self.hash_mb}
            if "UCI_ShowWDL" in self._engine.options:
                config["UCI_ShowWDL"] = True
            self._engine.configure(config)

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            self._engine = None

    def evaluate_fen(
        self,
        fen: str,
        time_limit: float = 0.2,
        depth: int | None = None,
        multipv: int = 3,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any] | None:
        """Evaluate a FEN and return top-N lines plus White-perspective WDL & eval."""
        if cancel_event is not None and cancel_event.is_set():
            return None

        self.open()
        assert self._engine is not None

        board = chess.Board(fen)
        if board.is_game_over():
            outcome = board.outcome()
            if outcome is None or outcome.winner is None:
                wdl = (0.0, 100.0, 0.0)
                cp_white = 0.0
            elif outcome.winner == chess.WHITE:
                wdl = (100.0, 0.0, 0.0)
                cp_white = 10000.0
            else:
                wdl = (0.0, 0.0, 100.0)
                cp_white = -10000.0
            return {
                "fen": fen,
                "turn": "white" if board.turn == chess.WHITE else "black",
                "is_game_over": True,
                "cp_white": cp_white,
                "mate_white": None,
                "wdl_white": {"win": wdl[0], "draw": wdl[1], "loss": wdl[2]},
                "lines": [],
            }

        limit = chess.engine.Limit(time=time_limit, depth=depth)
        legal_count = board.legal_moves.count()
        effective_multipv = max(1, min(multipv, legal_count))

        if cancel_event is None:
            infos = self._engine.analyse(board, limit, multipv=effective_multipv)
            if isinstance(infos, dict):
                infos = [infos]
        else:
            with self._engine.analysis(board, limit, multipv=effective_multipv) as analysis:
                for _ in analysis:
                    if cancel_event.is_set():
                        analysis.stop()
                        return None
                infos = list(analysis.multipv)
            if cancel_event.is_set():
                return None

        lines: list[EngineLine] = []
        for idx, info in enumerate(infos, start=1):
            pv = info.get("pv", [])
            if not pv:
                continue
            first_move = pv[0]
            san_first = board.san(first_move)
            pv_san: list[str] = []
            temp_board = board.copy()
            for mv in pv[:6]:
                if mv in temp_board.legal_moves:
                    pv_san.append(temp_board.san(mv))
                    temp_board.push(mv)
                else:
                    break

            score = info["score"]
            cp_white = score_to_cp(score, chess.WHITE)
            mate_white = score.pov(chess.WHITE).mate()
            w_pct, d_pct, l_pct = extract_wdl(info, chess.WHITE)

            lines.append(
                EngineLine(
                    rank=idx,
                    uci=first_move.uci(),
                    san=san_first,
                    cp_white=round(cp_white, 1),
                    mate_white=mate_white,
                    win_pct_white=w_pct,
                    draw_pct=d_pct,
                    loss_pct_white=l_pct,
                    pv_san=pv_san,
                )
            )

        best = lines[0] if lines else None
        top_info = infos[0] if infos else {}
        return {
            "fen": fen,
            "turn": "white" if board.turn == chess.WHITE else "black",
            "is_game_over": False,
            "depth": int(top_info.get("depth", 0) or 0),
            "nps": int(top_info.get("nps", 0) or 0),
            "cp_white": best.cp_white if best else 0.0,
            "mate_white": best.mate_white if best else None,
            "wdl_white": {
                "win": best.win_pct_white if best else 33.3,
                "draw": best.draw_pct if best else 33.4,
                "loss": best.loss_pct_white if best else 33.3,
            },
            "lines": [line.to_dict() for line in lines],
        }

    def analyze_pgn(
        self,
        pgn_text: str,
        time_per_ply: float = 0.04,
        depth: int | None = None,
        multipv: int = 3,
        max_plies: int = 200,
        on_progress: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Analyze every ply of a PGN game and return headers + per-ply evaluations."""
        self.open()
        assert self._engine is not None

        game = chess.pgn.read_game(io.StringIO(pgn_text))
        if game is None:
            raise ValueError("Could not parse a valid PGN game.")

        headers = dict(game.headers)
        board = game.board()
        limit = chess.engine.Limit(time=time_per_ply, depth=depth)
        mainline_nodes = list(game.mainline())
        total_expected = min(len(mainline_nodes), max_plies)

        # Parse time control increment if present (e.g., "300+3")
        increment = 0.0
        tc = headers.get("TimeControl", "")
        if "+" in tc:
            try:
                increment = float(tc.split("+")[1])
            except ValueError:
                increment = 0.0

        prev_clk: dict[chess.Color, float | None] = {chess.WHITE: None, chess.BLACK: None}
        plies: list[PlyAnalysis] = []

        # Cache pre-move analysis of next board using post-move analysis?
        # Evaluating pre-move directly with multipv gives top-3 + eval gap cleanly.
        for ply_idx, node in enumerate(mainline_nodes, start=1):
            if ply_idx > max_plies:
                break
            if cancel_event is not None and cancel_event.is_set():
                break

            move = node.move
            mover = board.turn
            fen_before = board.fen()
            san = board.san(move)
            uci = move.uci()

            legal_count = board.legal_moves.count()
            effective_multipv = max(1, min(multipv, legal_count))
            infos = self._engine.analyse(board, limit, multipv=effective_multipv)
            if isinstance(infos, dict):
                infos = [infos]

            top_ucis: list[str] = []
            top_cps_mover: list[float] = []
            top_lines: list[dict[str, Any]] = []

            for rank, info in enumerate(infos, start=1):
                pv = info.get("pv", [])
                if not pv:
                    continue
                mv_uci = pv[0].uci()
                mv_san = board.san(pv[0])
                pv_san: list[str] = []
                temp_board = board.copy()
                for pv_mv in pv[:6]:
                    if pv_mv in temp_board.legal_moves:
                        pv_san.append(temp_board.san(pv_mv))
                        temp_board.push(pv_mv)
                    else:
                        break
                cp_mover = score_to_cp(info["score"], mover)
                cp_white = score_to_cp(info["score"], chess.WHITE)
                w_pct, d_pct, l_pct = extract_wdl(info, chess.WHITE)
                top_ucis.append(mv_uci)
                top_cps_mover.append(cp_mover)
                top_lines.append(
                    {
                        "rank": rank,
                        "uci": mv_uci,
                        "san": mv_san,
                        "cp_white": round(cp_white, 1),
                        "win_pct_white": w_pct,
                        "draw_pct": d_pct,
                        "loss_pct_white": l_pct,
                        "pv_san": pv_san,
                    }
                )

            best_uci = top_ucis[0] if top_ucis else uci
            best_san = top_lines[0]["san"] if top_lines else san
            best_cp_mover = top_cps_mover[0] if top_cps_mover else 0.0
            eval_before_cp_white = (
                top_lines[0]["cp_white"] if top_lines else 0.0
            )
            eval_gap_top1_top2 = (
                max(0.0, top_cps_mover[0] - top_cps_mover[1])
                if len(top_cps_mover) >= 2
                else 0.0
            )

            # Push played move and evaluate resulting position
            board.push(move)
            fen_after = board.fen()

            if board.is_game_over():
                outcome = board.outcome()
                if outcome is None or outcome.winner is None:
                    eval_after_cp_mover = 0.0
                    eval_after_cp_white = 0.0
                    wdl_after_white = (0.0, 100.0, 0.0)
                elif outcome.winner == mover:
                    eval_after_cp_mover = 10000.0
                    eval_after_cp_white = 10000.0 if mover == chess.WHITE else -10000.0
                    wdl_after_white = (100.0, 0.0, 0.0) if mover == chess.WHITE else (0.0, 0.0, 100.0)
                else:
                    eval_after_cp_mover = -10000.0
                    eval_after_cp_white = -10000.0 if mover == chess.WHITE else 10000.0
                    wdl_after_white = (0.0, 0.0, 100.0) if mover == chess.WHITE else (100.0, 0.0, 0.0)
            else:
                after_info = self._engine.analyse(board, limit, multipv=1)
                if isinstance(after_info, list):
                    after_info = after_info[0]
                eval_after_cp_mover = score_to_cp(after_info["score"], mover)
                eval_after_cp_white = score_to_cp(after_info["score"], chess.WHITE)
                wdl_after_white = extract_wdl(after_info, chess.WHITE)

            is_top1 = uci == best_uci
            is_top2 = uci in top_ucis[:2]
            is_top3 = uci in top_ucis[:3]

            # Centipawn loss (0 if played move matched or beat engine search)
            raw_cpl = max(0.0, best_cp_mover - eval_after_cp_mover)
            cpl = 0.0 if is_top1 else min(MAX_CPL_CAP, raw_cpl)

            win_prob_before = cp_to_win_prob(best_cp_mover)
            win_prob_after = cp_to_win_prob(eval_after_cp_mover)
            win_prob_loss = max(0.0, win_prob_before - win_prob_after)
            quality = classify_move_quality(win_prob_loss, is_top1)

            clk = node.clock() if hasattr(node, "clock") else None
            if clk is None:
                raw_comments = getattr(node, "comments", None)
                comment_str = " ".join(raw_comments) if raw_comments else getattr(node, "comment", "")
                clk = parse_clock_seconds(comment_str)
            move_time: float | None = None
            if clk is not None and prev_clk[mover] is not None:
                move_time = max(0.0, prev_clk[mover] - clk + increment)
            if clk is not None:
                prev_clk[mover] = clk

            plies.append(
                PlyAnalysis(
                    ply=ply_idx,
                    move_number=(ply_idx + 1) // 2,
                    color="white" if mover == chess.WHITE else "black",
                    san=san,
                    uci=uci,
                    fen_before=fen_before,
                    fen_after=fen_after,
                    best_move_uci=best_uci,
                    best_move_san=best_san,
                    eval_before_cp_white=round(eval_before_cp_white, 1),
                    eval_after_cp_white=round(eval_after_cp_white, 1),
                    cpl=round(cpl, 1),
                    win_prob_before=round(win_prob_before, 4),
                    win_prob_after=round(win_prob_after, 4),
                    win_prob_loss=round(win_prob_loss, 4),
                    wdl_after_white=wdl_after_white,
                    is_top1=is_top1,
                    is_top2=is_top2,
                    is_top3=is_top3,
                    eval_gap_top1_top2=round(eval_gap_top1_top2, 1),
                    quality=quality,
                    clock_seconds=clk,
                    move_time_seconds=round(move_time, 2) if move_time is not None else None,
                    top_lines=top_lines,
                )
            )
            if on_progress is not None:
                on_progress(ply_idx, total_expected, san)

        return {
            "headers": headers,
            "total_plies": len(plies),
            "plies": [p.to_dict() for p in plies],
        }
