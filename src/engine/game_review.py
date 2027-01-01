"""Chess.com-style post-game review builder: 10-tier move tags, phase accuracy, ratings & coach notes."""

from __future__ import annotations

import math
from typing import Any

import chess

REVIEW_TAGS = (
    "Brilliant",
    "Great",
    "Best",
    "Excellent",
    "Good",
    "Book",
    "Inaccuracy",
    "Mistake",
    "Miss",
    "Blunder",
)

PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

OPENING_BOOK: list[tuple[str, str, list[str]]] = [
    ("C70", "Ruy Lopez: Morphy Defense", ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O"]),
    ("C65", "Ruy Lopez: Berlin Defense", ["e4", "e5", "Nf3", "Nc6", "Bb5", "Nf6", "O-O", "Nxe4"]),
    ("C60", "Ruy Lopez", ["e4", "e5", "Nf3", "Nc6", "Bb5"]),
    ("C50", "Italian Game: Giuoco Piano", ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "c3", "Nf6"]),
    ("C55", "Italian Game: Two Knights Defense", ["e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6", "d3"]),
    ("C50", "Italian Game", ["e4", "e5", "Nf3", "Nc6", "Bc4"]),
    ("C45", "Scotch Game", ["e4", "e5", "Nf3", "Nc6", "d4", "exd4", "Nxd4", "Nf6"]),
    ("C42", "Petrov's Defense", ["e4", "e5", "Nf3", "Nf6", "Nxe5", "d6"]),
    ("C41", "Philidor Defense", ["e4", "e5", "Nf3", "d6", "d4"]),
    ("C30", "King's Gambit", ["e4", "e5", "f4", "exf4"]),
    ("C25", "Vienna Game", ["e4", "e5", "Nc3", "Nf6"]),
    ("B90", "Sicilian Defense: Najdorf", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6"]),
    ("B70", "Sicilian Defense: Dragon", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "g6"]),
    ("B32", "Sicilian Defense: Open", ["e4", "c5", "Nf3", "Nc6", "d4", "cxd4", "Nxd4"]),
    ("B22", "Sicilian Defense: Alapin", ["e4", "c5", "c3", "Nf6"]),
    ("B20", "Sicilian Defense", ["e4", "c5"]),
    ("C11", "French Defense: Classical", ["e4", "e6", "d4", "d5", "Nc3", "Nf6"]),
    ("C02", "French Defense: Advance", ["e4", "e6", "d4", "d5", "e5", "c5"]),
    ("C00", "French Defense", ["e4", "e6", "d4", "d5"]),
    ("B18", "Caro-Kann Defense: Classical", ["e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4"]),
    ("B12", "Caro-Kann Defense: Advance", ["e4", "c6", "d4", "d5", "e5", "Bf5"]),
    ("B10", "Caro-Kann Defense", ["e4", "c6", "d4", "d5"]),
    ("B01", "Scandinavian Defense", ["e4", "d5", "exd5", "Qxd5", "Nc3"]),
    ("B07", "Pirc Defense", ["e4", "d6", "d4", "Nf6", "Nc3", "g6"]),
    ("D37", "Queen's Gambit Declined", ["d4", "d5", "c4", "e6", "Nc3", "Nf6", "Bg5"]),
    ("D10", "Slav Defense", ["d4", "d5", "c4", "c6", "Nf3", "Nf6"]),
    ("D20", "Queen's Gambit Accepted", ["d4", "d5", "c4", "dxc4", "Nf3"]),
    ("D06", "Queen's Gambit", ["d4", "d5", "c4"]),
    ("D02", "London System", ["d4", "d5", "Bf4", "Nf6", "e3"]),
    ("E60", "King's Indian Defense", ["d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "e4", "d6"]),
    ("E20", "Nimzo-Indian Defense", ["d4", "Nf6", "c4", "e6", "Nc3", "Bb4"]),
    ("E00", "Catalan Opening", ["d4", "Nf6", "c4", "e6", "g3", "d5"]),
    ("A46", "London System", ["d4", "Nf6", "Bf4", "e6", "e3"]),
    ("A20", "English Opening", ["c4", "e5", "Nc3", "Nf6"]),
    ("A30", "English Opening: Symmetrical", ["c4", "c5", "Nc3", "Nc6"]),
    ("A09", "Réti Opening", ["Nf3", "d5", "c4", "e6"]),
]


def detect_opening_prefix(sans: list[str]) -> dict[str, Any]:
    """Match the longest ECO opening prefix from the played SAN moves."""
    best_eco = ""
    best_name = ""
    best_len = 0
    for eco, name, seq in OPENING_BOOK:
        if len(seq) <= best_len or len(seq) > len(sans):
            continue
        if all(sans[i] == seq[i] for i in range(len(seq))):
            best_eco = eco
            best_name = name
            best_len = len(seq)
    return {"eco": best_eco, "name": best_name, "book_plies": best_len}


def _material_balance(board: chess.Board, color: chess.Color) -> int:
    own = 0
    opp = 0
    for pt, val in PIECE_VALUES.items():
        if val == 0:
            continue
        own += len(board.pieces(pt, color)) * val
        opp += len(board.pieces(pt, not color)) * val
    return own - opp


def _is_sacrifice_brilliant(ply: dict[str, Any]) -> bool:
    """Heuristic for sound sacrificial moves (Brilliant !!)."""
    win_prob_loss = float(ply.get("win_prob_loss", 1.0))
    cpl = float(ply.get("cpl", 999.0))
    if win_prob_loss > 0.015 or cpl > 15.0:
        return False

    color = chess.WHITE if ply.get("color") == "white" else chess.BLACK
    eval_before_white = float(ply.get("eval_before_cp_white", 0.0))
    eval_after_white = float(ply.get("eval_after_cp_white", 0.0))
    eval_before_mover = eval_before_white if color == chess.WHITE else -eval_before_white
    eval_after_mover = eval_after_white if color == chess.WHITE else -eval_after_white

    if eval_before_mover < -150.0 or eval_after_mover < 50.0:
        return False

    try:
        board_before = chess.Board(ply["fen_before"])
        move = chess.Move.from_uci(ply["uci"])
        board_after = chess.Board(ply["fen_after"])
    except (ValueError, KeyError):
        return False

    moved_piece = board_before.piece_at(move.from_square)
    if moved_piece is None or moved_piece.piece_type == chess.KING:
        return False

    mat_before = _material_balance(board_before, color)
    mat_after = _material_balance(board_after, color)
    opponent = not color

    if not board_after.is_game_over() and board_after.is_attacked_by(opponent, move.to_square):
        moved_val = PIECE_VALUES.get(moved_piece.piece_type, 0)
        captured = board_before.piece_at(move.to_square)
        captured_val = PIECE_VALUES.get(captured.piece_type, 0) if captured else 0
        attackers = board_after.attackers(opponent, move.to_square)
        min_attacker_val = min(
            (
                PIECE_VALUES.get(board_after.piece_at(sq).piece_type, 9)
                for sq in attackers
                if board_after.piece_at(sq)
            ),
            default=9,
        )
        if (
            moved_val >= 3
            and moved_val > captured_val
            and (not board_after.is_attacked_by(color, move.to_square) or moved_val > min_attacker_val)
        ):
            return True

    if mat_after <= mat_before and not board_before.is_capture(move):
        for sq in chess.SQUARES:
            p = board_after.piece_at(sq)
            if p and p.color == color and PIECE_VALUES.get(p.piece_type, 0) >= 3:
                if board_after.is_attacked_by(opponent, sq) and not board_after.is_attacked_by(color, sq):
                    if bool(ply.get("is_top1")) and float(ply.get("eval_gap_top1_top2", 0.0)) >= 35.0:
                        return True
    return False


def _format_cp_eval(cp_white: float) -> str:
    if abs(cp_white) >= 9999.0:
        return "#" if cp_white > 0 else "-#"
    if abs(cp_white) >= 9000.0:
        moves_to_mate = max(1, int(round((10000.0 - abs(cp_white)) / 100.0)))
        return f"M{moves_to_mate}" if cp_white > 0 else f"-M{moves_to_mate}"
    pawns = cp_white / 100.0
    if abs(pawns) < 0.05:
        return "0.0"
    return f"+{pawns:.2f}" if pawns > 0 else f"{pawns:.2f}"


def _classify_review_tag(
    ply: dict[str, Any],
    is_book: bool,
    brilliant_count_for_side: int,
) -> str:
    if is_book and float(ply.get("win_prob_loss", 0.0)) <= 0.04:
        return "Book"

    is_top1 = bool(ply.get("is_top1"))
    wpl = float(ply.get("win_prob_loss", 0.0))
    gap = float(ply.get("eval_gap_top1_top2", 0.0))
    color = ply.get("color", "white")
    best_cp_white = float(ply.get("eval_before_cp_white", 0.0))
    best_cp_mover = best_cp_white if color == "white" else -best_cp_white

    if brilliant_count_for_side < 3 and _is_sacrifice_brilliant(ply):
        return "Brilliant"
    if is_top1 and gap >= 120.0:
        return "Great"
    if best_cp_mover >= 220.0 and gap >= 120.0 and wpl >= 0.08:
        return "Miss"
    if is_top1 or wpl <= 0.005:
        return "Best"
    if wpl <= 0.02:
        return "Excellent"
    if wpl <= 0.05:
        return "Good"
    if wpl <= 0.10:
        return "Inaccuracy"
    if wpl <= 0.20:
        return "Mistake"
    return "Blunder"


def _build_coach_comment(
    ply: dict[str, Any],
    tag: str,
    opening_name: str,
    is_first_non_book: bool,
) -> str:
    move_label = f"{ply['move_number']}{'.' if ply['color'] == 'white' else '...'} {ply['san']}"
    best_san = ply.get("best_move_san", ply["san"])
    eval_after = _format_cp_eval(float(ply.get("eval_after_cp_white", 0.0)))
    cpl = float(ply.get("cpl", 0.0))
    top_lines = ply.get("top_lines") or []
    pv_list = top_lines[0].get("pv_san", []) if top_lines else []
    pv_preview = " ".join(pv_list[:5])

    if tag == "Book":
        return f"{move_label} follows opening theory{f' ({opening_name})' if opening_name else ''}."

    prefix = f"Leaves opening theory ({opening_name}). " if is_first_non_book and opening_name else ""

    if str(ply.get("san", "")).endswith("#"):
        return f"{move_label} delivers checkmate!"

    if tag == "Brilliant":
        return (
            f"{prefix}Brilliant sacrifice! {move_label} creates sharp tactical problems "
            f"while maintaining control (eval {eval_after})."
        )
    if tag == "Great":
        return (
            f"{prefix}Great move! {move_label} is the only continuation that holds the edge "
            f"(eval {eval_after})."
        )
    if tag == "Best":
        return f"{prefix}{move_label} is the engine's top choice (eval {eval_after})."
    if tag == "Excellent":
        return f"{prefix}{move_label} is an accurate move (eval {eval_after}, {cpl:.0f} cp loss)."
    if tag == "Good":
        return f"{prefix}{move_label} is a solid practical choice (eval {eval_after})."
    if tag == "Miss":
        return (
            f"{prefix}Missed opportunity: {move_label} lets a winning edge slip. "
            f"{best_san} was stronger{f' ({pv_preview})' if pv_preview else ''}."
        )
    if tag == "Inaccuracy":
        return (
            f"{prefix}Inaccuracy ({cpl:.0f} cp). {best_san} kept tighter control"
            f"{f' via {pv_preview}' if pv_preview else ''}."
        )
    if tag == "Mistake":
        return (
            f"{prefix}Mistake (-{cpl / 100.0:.2f}). {best_san} was much stronger"
            f"{f': {pv_preview}' if pv_preview else ''}."
        )
    return (
        f"{prefix}Blunder (-{cpl / 100.0:.2f})! {best_san} was needed"
        f"{f' ({pv_preview})' if pv_preview else ''}."
    )


def _side_accuracy(side_plies: list[dict[str, Any]]) -> float | None:
    if not side_plies:
        return None
    accs: list[float] = []
    for p in side_plies:
        wpl = max(0.0, float(p.get("win_prob_loss", 0.0)))
        acc = 103.1668 * math.exp(-4.354 * wpl) - 3.1669
        accs.append(max(0.0, min(100.0, acc)))
    return round(sum(accs) / len(accs), 1)


def _estimate_game_rating(acpl: float, accuracy_pct: float, counts: dict[str, int], total_moves: int) -> int:
    """Calibrate single-game performance rating estimate from ACPL and error discipline."""
    if total_moves == 0:
        return 1200
    clamped_acpl = max(12.0, min(200.0, acpl))
    acpl_est = 400.0 - math.log(clamped_acpl / 145.0) / 0.00095
    blunder_penalty = counts.get("Blunder", 0) * 65.0 + counts.get("Mistake", 0) * 20.0
    acc_blend = 400.0 + (accuracy_pct / 100.0) ** 2.1 * 2350.0
    rating = 0.65 * acpl_est + 0.35 * acc_blend - blunder_penalty * (10.0 / max(total_moves, 10))
    return int(round(max(400.0, min(2850.0, rating)) / 10.0) * 10)


def build_game_review(analysis: dict[str, Any]) -> dict[str, Any]:
    """Enrich StockfishAnalyzer.analyze_pgn output with Chess.com-style Game Review analytics."""
    plies = analysis.get("plies", [])
    headers = analysis.get("headers", {})
    sans = [str(p.get("san", "")) for p in plies]
    opening = detect_opening_prefix(sans)
    if not opening["name"] and headers.get("Opening"):
        opening = {
            "eco": headers.get("ECO", ""),
            "name": headers.get("Opening", ""),
            "book_plies": min(6, len(plies)),
        }

    book_plies = int(opening["book_plies"])
    brilliant_counts = {"white": 0, "black": 0}
    review_plies: list[dict[str, Any]] = []

    for idx, p in enumerate(plies):
        color = str(p.get("color", "white"))
        in_book = idx < book_plies
        tag = _classify_review_tag(p, is_book=in_book, brilliant_count_for_side=brilliant_counts[color])
        if tag == "Brilliant":
            brilliant_counts[color] += 1

        is_first_non_book = book_plies > 0 and idx == book_plies
        comment = _build_coach_comment(
            p, tag=tag, opening_name=opening["name"], is_first_non_book=is_first_non_book
        )
        review_plies.append(
            {
                "ply": p["ply"],
                "tag": tag,
                "coach_comment": comment,
            }
        )

    tag_map = {item["ply"]: item for item in review_plies}

    side_summaries: dict[str, Any] = {}
    for color in ("white", "black"):
        side_plies = [p for p in plies if p.get("color") == color]
        counts = {t: 0 for t in REVIEW_TAGS}
        for p in side_plies:
            t = tag_map[p["ply"]]["tag"]
            counts[t] = counts.get(t, 0) + 1

        overall_acc = _side_accuracy(side_plies) or 0.0
        acpl = round(
            sum(float(p.get("cpl", 0.0)) for p in side_plies) / max(1, len(side_plies)), 1
        )
        op_acc = _side_accuracy([p for p in side_plies if p["ply"] <= 20])
        mid_acc = _side_accuracy([p for p in side_plies if 21 <= p["ply"] <= 60])
        end_acc = _side_accuracy([p for p in side_plies if p["ply"] > 60])
        est_rating = _estimate_game_rating(acpl, overall_acc, counts, len(side_plies))

        side_summaries[color] = {
            "accuracy_pct": overall_acc,
            "acpl": acpl,
            "estimated_rating": est_rating,
            "counts": counts,
            "phases": {
                "opening": op_acc,
                "middlegame": mid_acc,
                "endgame": end_acc,
            },
        }

    scored_moments: list[tuple[float, int, dict[str, Any]]] = []
    for idx, p in enumerate(plies):
        meta = tag_map[p["ply"]]
        tag = meta["tag"]
        wpl = float(p.get("win_prob_loss", 0.0))
        score = 0.0
        if tag == "Brilliant":
            score = 1.0
        elif tag == "Great":
            score = 0.65
        elif tag == "Blunder":
            score = 0.8 + wpl
        elif tag == "Miss":
            score = 0.72 + wpl
        elif tag == "Mistake":
            score = 0.45 + wpl
        elif str(p.get("san", "")).endswith("#"):
            score = 1.1

        if score >= 0.45:
            move_str = f"{p['move_number']}{'.' if p['color'] == 'white' else '...'} {p['san']}"
            scored_moments.append(
                (
                    score,
                    idx,
                    {
                        "ply_idx": idx,
                        "ply": p["ply"],
                        "color": p["color"],
                        "move": move_str,
                        "tag": tag,
                        "win_prob_loss": round(wpl, 3),
                        "comment": meta["coach_comment"],
                    },
                )
            )

    scored_moments.sort(key=lambda x: x[0], reverse=True)
    selected_moments = sorted([item[2] for item in scored_moments[:6]], key=lambda m: m["ply_idx"])

    return {
        "opening": opening,
        "ply_reviews": review_plies,
        "white": side_summaries["white"],
        "black": side_summaries["black"],
        "key_moments": selected_moments,
    }
