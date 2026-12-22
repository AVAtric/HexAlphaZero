"""Chess rules (FIDE 8x8 and Los Alamos 6x6) and their fit into the generic AlphaZero code."""
import json
import random

import numpy as np
import pytest

from hexzero import advisor
from hexzero.config import MCTSConfig, config_from_dict, load_config, validate
from hexzero.evaluator import RolloutEvaluator
from hexzero.games import GAMES, get_game
from hexzero.games.chess import (KING, KNIGHT, PAWN, QUEEN, ROOK, ChessState, _tables, action_source, action_target,
                                 action_to_str, max_plies, parse_square, san, str_to_action)
from hexzero.learning import build_knowledge, size_key
from hexzero.mcts import MCTS

LETTER = {"p": PAWN, "n": KNIGHT, "b": 3, "r": ROOK, "q": QUEEN, "k": KING}


def fen(text: str) -> ChessState:
    """A position from the board and side fields of a FEN record (castling follows from the pieces)."""
    rows, side = text.split()[:2]
    board = []
    for row in rows.split("/"):
        for ch in row:
            board += [0] * int(ch) if ch.isdigit() else [LETTER[ch.lower()] * (1 if ch.isupper() else -1)]
    return ChessState.from_board(board, 1 if side == "w" else -1)


def perft(state: ChessState, depth: int) -> int:
    """Leaf count of the move tree; draw rules do not cut it short (as in standard perft)."""
    actions = state.legal_actions()
    if depth == 1:
        return len(actions)
    total = 0
    for a in actions:
        child = state.copy().play(a)
        child.over, child.winner, child._legal = False, 0, None
        total += perft(child, depth - 1)
    return total


def play(state: ChessState, *moves: str) -> ChessState:
    for m in moves:
        state.play(str_to_action(m, state.size))
    return state


@pytest.mark.parametrize("position, counts", [
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w", [20, 400, 8902]),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w", [48, 2039]),   # "Kiwipete"
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w", [14, 191, 2812]),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w", [6, 264, 9467]),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w", [44, 1486]),
])
def test_perft(position, counts):
    state = fen(position)
    assert [perft(state, d + 1) for d in range(len(counts))] == counts


def test_start_position_and_sizes():
    s = ChessState(8)
    assert s.to_play == 1 and len(s.legal_actions()) == 20 and s.kings == [parse_square("e1", 8), parse_square("e8", 8)]
    small = ChessState(6)
    assert len(small.legal_actions()) == 10  # Los Alamos: 6 single pawn steps and 4 knight moves
    assert all(abs(v) != 3 for v in small.board)  # no bishops
    assert max_plies(6) < max_plies(8)
    with pytest.raises(ValueError):
        ChessState(7)


def test_castling_both_sides_and_lost_rights():
    s = fen("r3k2r/8/8/8/8/8/8/R3K2R w")
    names = {action_to_str(a, 8) for a in s.legal_actions()}
    assert {"e1-g1", "e1-c1"} <= names
    castled = s.copy().play(str_to_action("e1g1", 8))
    assert castled.board[parse_square("f1", 8)] == ROOK and castled.board[parse_square("g1", 8)] == KING
    play(s, "a1b1", "a8b8", "b1a1", "b8a8")  # both queen-side rooks went away and back: those rights are lost
    names = {action_to_str(a, 8) for a in s.legal_actions()}
    assert "e1-g1" in names and "e1-c1" not in names


def test_no_castling_through_check():
    s = fen("4k3/8/8/8/8/8/5r2/R3K2R w")  # the rook on f2 attacks f1
    names = {action_to_str(a, 8) for a in s.legal_actions()}
    assert "e1-g1" not in names and "e1-c1" in names


def test_en_passant():
    s = play(ChessState(8), "e2e4", "a7a6", "e4e5", "d7d5")
    a = str_to_action("e5d6", 8)
    assert a in s.legal_actions() and san(s, a) == "exd6"
    s.play(a)
    assert s.board[parse_square("d5", 8)] == 0 and s.board[parse_square("d6", 8)] == PAWN
    s = play(ChessState(8), "e2e4", "a7a6", "e4e5", "d7d5", "h2h3", "h7h6")
    assert str_to_action("e5d6", 8) not in s.legal_actions()  # only right after the double step


def test_promotions_and_their_names():
    s = fen("7k/4P3/8/8/8/8/8/K7 w")
    moves = sorted(san(s, a) for a in s.legal_actions() if action_source(a, 8) == parse_square("e7", 8))
    assert moves == ["e8=B", "e8=N", "e8=Q+", "e8=R+"]
    for text, name, piece in (("e7-e8=Q", "e7-e8", QUEEN), ("e7e8n", "e7-e8=N", KNIGHT), ("e7e8r", "e7-e8=R", ROOK)):
        a = str_to_action(text, 8)
        assert action_to_str(a, 8) == name  # a queen promotion is the plain move
        after = s.copy().play(a)
        assert after.board[parse_square("e8", 8)] == piece


def test_los_alamos_rules():
    s = ChessState(6)
    assert all(abs(action_target(a, 6) - action_source(a, 6)) != 12 for a in s.legal_actions())  # no double step
    board = [0] * 36
    board[parse_square("b5", 6)] = PAWN
    board[parse_square("a1", 6)] = KING
    board[parse_square("f6", 6)] = -KING
    s = ChessState.from_board(board, 1, 6)
    promos = {san(s, a) for a in s.legal_actions() if action_source(a, 6) == parse_square("b5", 6)}
    assert promos == {"b6=Q+", "b6=N", "b6=R+"}  # no bishops on 6x6


def test_checkmate_and_stalemate():
    s = play(ChessState(8), "f2f3", "e7e5", "g2g4", "d8h4")
    assert s.over and s.winner == -1 and s.reason == "checkmate" and s.terminal_value() == -1
    s = fen("7k/5Q2/6K1/8/8/8/8/8 b")
    assert s.legal_actions() == []
    s._finish(s._key())
    assert s.over and s.winner == 0 and s.reason == "stalemate"


def test_draw_rules():
    s = ChessState(8)
    for _ in range(2):
        play(s, "g1f3", "g8f6", "f3g1", "f6g8")
    assert s.over and s.winner == 0 and s.reason == "threefold repetition"
    s = fen("7k/8/8/8/8/8/8/K5R1 w")
    s.clock = 99
    play(s, "g1g2")
    assert s.over and s.reason == "fifty-move rule"
    s = fen("7k/8/8/8/8/8/5n2/K5Q1 w")
    play(s, "g1f2")  # the queen takes the knight: king and queen against king play on
    assert not s.over
    s = fen("7k/8/8/8/8/8/6q1/K4B2 w")
    play(s, "f1g2")  # bishop takes queen: king and bishop against king
    assert s.over and s.reason == "insufficient material" and s.winner == 0


def test_from_board_checks_the_position():
    with pytest.raises(ValueError):
        ChessState.from_board([0] * 64, 1)  # no kings
    board = fen("4k3/8/8/8/8/8/8/4K3 w").board
    board[parse_square("a8", 8)] = PAWN  # a pawn on the last row
    with pytest.raises(ValueError):
        ChessState.from_board(board, 1)
    with pytest.raises(ValueError):
        fen("4k2R/8/8/8/8/8/8/4K3 w")  # Black is in check but White is to move


def test_canonical_view_is_an_involution():
    for n in (6, 8):
        perm = _tables(n)[3]
        assert (perm[perm] == np.arange(len(perm))).all()
    rng = random.Random(3)
    s = ChessState(8)
    for _ in range(9):
        s.play(rng.choice(s.legal_actions()))
    assert s.to_play == -1
    mask = np.zeros(s.num_actions, np.float32)
    mask[s.legal_actions()] = 1
    canon = s.policy_to_canonical(mask)
    assert (s.policy_from_canonical(canon) == mask).all()
    # the same position with colours swapped and the board mirrored looks the same to the side to move
    board = np.asarray(s.board).reshape(8, 8)
    swapped = ChessState.from_board(-board[::-1], 1)
    assert (ChessState.from_board(board, -1).encode()[:12] == swapped.encode()[:12]).all()


def test_notation_round_trip():
    rng = random.Random(0)
    s = ChessState(8)
    for _ in range(40):
        if s.over:
            break
        for a in s.legal_actions():
            assert str_to_action(action_to_str(a, 8), 8) == a
            assert action_target(a, 8) != action_source(a, 8)
        s.play(rng.choice(s.legal_actions()))
    assert str_to_action("e2e4", 8) == str_to_action("e2-e4", 8)
    with pytest.raises(ValueError):
        str_to_action("z9z9", 8)


def test_standard_algebraic_notation():
    s = ChessState(8)
    line = []
    for m in ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5", "d7d5", "e4d5", "f6d5", "g5f7", "e8f7",
              "d1f3", "f7e6", "b1c3", "c6b4", "e1g1"):
        a = str_to_action(m, 8)
        line.append(san(s, a))
        s.play(a)
    assert " ".join(line) == "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Nxd5 Nxf7 Kxf7 Qf3+ Ke6 Nc3 Nb4 O-O"
    s = fen("4k3/8/8/8/8/8/8/R3K2R w")
    assert san(s, str_to_action("e1c1", 8)) == "O-O-O" and san(s, str_to_action("a1d1", 8)) == "Rd1"
    assert get_game("chess").move_text(s, str_to_action("h1h8", 8)) == "Rh8+"
    s = fen("4k3/8/8/8/8/8/4K3/R6R w")
    assert san(s, str_to_action("a1d1", 8)) == "Rad1"
    s = fen("4k3/8/R7/8/8/8/4K3/R7 w")
    assert san(s, str_to_action("a1a3", 8)) == "R1a3"


def test_mcts_finds_a_mate_in_one():
    s = fen("6k1/5ppp/8/8/8/8/8/R5K1 w")  # Ra8#
    tree = MCTS(MCTSConfig(dirichlet_epsilon=0.0, reuse_tree=False), np.random.default_rng(0))
    tree.set_root(s)
    tree.search(RolloutEvaluator(1, 0), 200)
    assert action_to_str(tree.select_action(0.0), 8) == "a1-a8" and tree.root_value() > 0.9


def test_spec_and_registry():
    spec = GAMES["chess"]
    assert spec.num_actions(8) == 73 * 64 and spec.input_planes == 21 and spec.draws
    assert spec.board_text(6) == "Los Alamos 6x6" and size_key({"game": {"name": "chess", "board_size": 6}}) == "chess6"
    state = spec.new(8)
    x = state.encode()
    assert x.shape == (20, 8, 8)
    with pytest.raises(ValueError):
        spec.check_size(7)
    assert set(spec.look.pieces.values()) <= {f"{c}-{p}" for c in ("white", "black")
                                              for p in ("pawn", "knight", "bishop", "rook", "queen", "king")}


def test_random_playouts_end():
    rng = random.Random(1)
    results = {ChessState(6).random_playout_winner(rng) for _ in range(20)}
    assert results <= {-1, 0, 1}


def test_wizard_plans_a_chess_run():
    knowledge = {**build_knowledge([], "here"), "hardware": {"cuda": False, "mps": False}}
    for size in (6, 8):
        r = advisor.wizard({"goal": "casual", "game": "chess", "board_size": size, "hours": 2, "device": "cpu"},
                           knowledge)
        values = r["values"]
        assert values["game"] == {**values["game"], "name": "chess", "board_size": size}
        validate(config_from_dict(values))


def test_tiny_chess_pipeline(tmp_path):
    from hexzero.pipeline import AlphaZeroPipeline
    overrides = [
        f"runs_dir={tmp_path.as_posix()}", "run_name=ch", "tensorboard=false", "game.name=chess",
        "game.board_size=6", "model.channels=8", "model.blocks=1",
        "mcts.num_simulations=6", "mcts.fast_simulations=3", "mcts.full_search_prob=1.0",
        "selfplay.games_per_iteration=2", "selfplay.concurrent_games=2", "selfplay.num_workers=0",
        "train.iterations=1", "train.batch_size=16", "train.min_replay_size=8", "train.warmup_steps=1",
        "eval.every=0",
    ]
    AlphaZeroPipeline(load_config(None, overrides)).run()
    rows = [json.loads(line) for line in open(tmp_path / "ch" / "metrics.jsonl")]
    assert [r["iteration"] for r in rows] == [0]
    from hexzero.agent import AlphaZeroAgent
    agent = AlphaZeroAgent.from_checkpoint(tmp_path / "ch" / "checkpoints" / "latest.pt", simulations=4, device="cpu")
    s = agent.new_game()
    assert s.game == "chess" and s.size == 6 and agent.select_action(s) in s.legal_actions()
