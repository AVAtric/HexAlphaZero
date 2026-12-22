"""Gomoku rules (freestyle five in a row), notation and the fit into search and training."""
import json
import random

import numpy as np
import pytest

from hexzero.config import load_config
from hexzero.games import get_game
from hexzero.games.gomoku import BLACK, WHITE, GomokuState, action_to_str, str_to_action


def play(state: GomokuState, moves: str) -> GomokuState:
    for m in moves.split():
        state.play(str_to_action(m, state.size))
    return state


def test_notation_counts_rows_from_the_bottom():
    assert action_to_str(7 * 15 + 7, 15) == "h8"  # the centre of the standard board
    assert str_to_action("a1", 9) == 8 * 9 and str_to_action("I9", 9) == 8
    with pytest.raises(ValueError):
        str_to_action("j1", 9)
    with pytest.raises(ValueError):
        GomokuState(6)


@pytest.mark.parametrize("black, white", [
    ("a1 b1 c1 d1 e1", "a3 b3 c3 d3"),            # across
    ("e1 e2 e3 e4 e5", "a3 b3 c3 d3"),            # down
    ("a1 b2 c3 d4 e5", "a3 b3 c4 d3"),            # diagonal
    ("e1 d2 c3 b4 a5", "g3 h3 g4 h4"),            # anti-diagonal
])
def test_five_in_a_row_wins(black, white):
    s = GomokuState(9)
    bs, ws = black.split(), white.split()
    for i, b in enumerate(bs):
        play(s, b)
        if i < len(ws):
            assert not s.over
            play(s, ws[i])
    assert s.over and s.winner == BLACK and s.reason == "5 in a row"
    assert sorted(action_to_str(c, 9) for c in s.winning_line()) == sorted(bs)
    assert s.terminal_value() == -1.0 and s.legal_actions() == []
    with pytest.raises(ValueError):
        s.play(0)


def test_four_does_not_win_and_an_overline_does():
    s = play(GomokuState(9), "a1 a9 b1 b9 d1 d9 e1 e9")
    assert not s.over  # two fours with a gap at c1
    play(s, "c1")
    assert s.over and s.winner == BLACK and s.reason == "5 in a row"
    s = play(GomokuState(9), "a1 a9 b1 b9 d1 d9 e1 e9 f1 f9")
    assert not s.over
    play(s, "c1")  # six in a row: freestyle counts it
    assert s.winner == BLACK and s.reason == "6 in a row"


def test_full_board_without_five_is_a_draw():
    n = 9
    # colour by (column + 2 row) mod 4: no line in any direction has more than two of a colour
    board = [BLACK if (c + 2 * r) % 4 < 2 else WHITE for r in range(n) for c in range(n)]
    for cell in range(n * n):
        assert len(GomokuState.from_board(board, BLACK, n).run_through(cell, board[cell])) < 5
    empty_one = board.copy()
    last = empty_one.index(BLACK)
    empty_one[last] = 0
    s = GomokuState.from_board(empty_one, BLACK, n)
    assert not s.over and s.legal_actions() == [last]
    s.play(last)
    assert s.over and s.winner == 0 and s.terminal_value() == 0.0 and s.reason == "board full"


def test_set_up_positions():
    s = GomokuState.from_board([0] * 81, None, 9)
    assert s.to_play == BLACK and s.num_moves == 0
    board = [0] * 81
    board[40] = BLACK
    assert GomokuState.from_board(board, None, 9).to_play == WHITE
    for c in range(5):
        board[c] = WHITE
    s = GomokuState.from_board(board, None, 9)
    assert s.over and s.winner == WHITE and s.winning_line() == (0, 1, 2, 3, 4)


def test_random_playouts_finish_and_stay_near_the_stones():
    rng = random.Random(0)
    s = play(GomokuState(15), "h8")
    results = [s.random_playout_winner(rng) for _ in range(30)]
    assert set(results) <= {-1, 0, 1} and s.num_moves == 1  # the position itself is unchanged


def test_mcts_completes_its_own_four_before_blocking():
    from hexzero.config import MCTSConfig
    from hexzero.evaluator import RolloutEvaluator
    from hexzero.mcts import MCTS
    # White to move: both have four; White's own five wins at once. Then: Black must block e9.
    for moves, want in (("a1 a9 b1 b9 c1 c9 d1 d9 h5", "e9"), ("e5 a9 e4 b9 e3 c9 a1 d9", "e9")):
        s = play(GomokuState(9), moves)
        tree = MCTS(MCTSConfig(dirichlet_epsilon=0.0, reuse_tree=False), np.random.default_rng(0))
        tree.set_root(s)
        tree.search(RolloutEvaluator(1, 0), 200)
        assert action_to_str(tree.select_action(0.0), 9) == want, moves


def test_spec_and_pipeline(tmp_path):
    spec = get_game("gomoku")
    assert spec.symmetry == "dihedral" and spec.size_ok(19) and not spec.size_ok(20)
    from hexzero.pipeline import AlphaZeroPipeline
    overrides = [
        f"runs_dir={tmp_path.as_posix()}", "run_name=g", "tensorboard=false", "game.name=gomoku",
        "game.board_size=7", "model.channels=8", "model.blocks=1",
        "mcts.num_simulations=8", "mcts.fast_simulations=4", "mcts.full_search_prob=1.0",
        "selfplay.games_per_iteration=4", "selfplay.concurrent_games=4", "selfplay.num_workers=0",
        "train.iterations=2", "train.batch_size=16", "train.min_replay_size=8", "train.warmup_steps=1",
        "eval.every=0",
    ]
    AlphaZeroPipeline(load_config(None, overrides)).run()
    rows = [json.loads(line) for line in open(tmp_path / "g" / "metrics.jsonl")]
    assert [r["iteration"] for r in rows] == [0, 1]
