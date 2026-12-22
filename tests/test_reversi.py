"""Reversi rules (Othello start, passes, scoring), dihedral augmentation and the fit into training."""
import json
import random

import numpy as np
import pytest

from hexzero import advisor
from hexzero.config import config_from_dict, load_config, validate
from hexzero.games import get_game
from hexzero.games.reversi import BLACK, WHITE, ReversiState, action_to_str, parse_square, str_to_action
from hexzero.learning import build_knowledge
from hexzero.replay_buffer import _dihedral


def board_from(rows: list[str]) -> list[int]:
    """'x' black, 'o' white, '.' empty; the first row is row 1 (the top)."""
    return [{"x": BLACK, "o": WHITE, ".": 0}[ch] for row in rows for ch in row.replace(" ", "")]


def perft(state: ReversiState, depth: int) -> int:
    actions = state.legal_actions()
    if depth == 1:
        return len(actions)
    return sum(perft(state.copy().play(a), depth - 1) for a in actions)


def test_perft_matches_the_published_counts():
    """OEIS A124004 (number of 8x8 Othello positions after n plies; no passes occur this early)."""
    assert [perft(ReversiState(8), d) for d in range(1, 8)] == [4, 12, 56, 244, 1396, 8200, 55092]


def test_start_and_notation():
    s = ReversiState(8)
    assert sorted(action_to_str(a, 8) for a in s.legal_actions()) == ["c4", "d3", "e6", "f5"]
    assert s.board[parse_square("d4", 8)] == WHITE and s.board[parse_square("e4", 8)] == BLACK
    assert str_to_action("D3", 8) == parse_square("d3", 8) == 2 * 8 + 3  # rows are counted from the top
    for n in (6, 10):
        assert len(ReversiState(n).legal_actions()) == 4 and ReversiState(n).count() == (2, 2)
    with pytest.raises(ValueError):
        ReversiState(7)
    with pytest.raises(ValueError):
        s.play(0)  # a1 encloses nothing


def test_a_move_turns_every_enclosed_line():
    s = ReversiState.from_board(board_from([
        "x . . x . . x .",
        ". o . o . o . .",
        ". . o o o . . .",
        "x o o . o o x .",
        ". . o o o . . .",
        ". o . o . o . .",
        "x . . x . . x .",
        ". . . . . . . .",
    ]), BLACK, 8)
    s.play(str_to_action("d4", 8))
    assert s.count() == (8 + 1 + 16, 0)  # all 16 white stones in the eight directions turn
    assert s.over and s.winner == BLACK and s.reason == "25 to 0"


def test_a_player_without_a_move_passes():
    # White to move has no move; Black has: White passes and Black moves again
    s = ReversiState.from_board(board_from([
        "x o . . . .",
        "x . . . . .",
        ". . . . . .",
        ". . . . . .",
        ". . . . . .",
        ". . . . . .",
    ]), WHITE, 6)
    assert s.to_play == BLACK and s.passed and not s.over
    s.play(str_to_action("c1", 6))
    assert s.over and s.winner == BLACK and s.terminal_value() == -1.0  # White, to move, has lost


def test_full_board_and_draw():
    rows = ["x o x o x o"] * 3 + ["o x o x o x"] * 2 + ["x o x o x ."]
    s = ReversiState.from_board(board_from(rows), WHITE, 6)
    assert s.count() == (18, 17)
    a = s.legal_actions()
    if a:
        s.play(a[0])
    assert s.over
    even = ReversiState.from_board(board_from(["x o x o x o"] * 3 + ["o x o x o x"] * 3), BLACK, 6)
    assert even.over and even.winner == 0 and even.terminal_value() == 0.0 and even.reason == "18 to 18"


def test_random_games_end_within_the_board():
    rng = random.Random(0)
    for n in (6, 8):
        for _ in range(20):
            s = ReversiState(n)
            while not s.over:
                s.play(rng.choice(s.legal_actions()))
            assert s.num_moves <= n * n - 4
            black, white = s.count()
            assert s.winner == (black > white) - (black < white)


def test_dihedral_augmentation_moves_policy_with_the_board():
    """The legal moves of a transformed position are the transformed legal moves."""
    rng = random.Random(5)
    s = ReversiState(8)
    for _ in range(12):
        s.play(rng.choice(s.legal_actions()))
    planes = np.repeat(s.encode()[None], 64, axis=0)
    policy = np.repeat(s.legal_mask().astype(np.float32)[None], 64, axis=0)
    out_planes, out_policy = _dihedral(planes, policy, 8, np.random.default_rng(0))
    seen = set()
    for p, q in zip(out_planes, out_policy):
        board = (p[0].astype(int) - p[1].astype(int)).reshape(-1) * s.to_play
        t = ReversiState.from_board(board, s.to_play, 8)
        assert np.array_equal(t.legal_mask(), q > 0)
        seen.add(board.tobytes())
    assert len(seen) == 8  # this position has no symmetry of its own: all eight images appear


def test_mcts_takes_the_corner():
    from hexzero.config import MCTSConfig
    from hexzero.evaluator import RolloutEvaluator
    from hexzero.mcts import MCTS
    s = ReversiState.from_board(board_from([
        ". o o o o x",
        ". . . . . .",
        ". . . . . .",
        ". . . . . .",
        ". . . . . .",
        ". . . . . .",
    ]), BLACK, 6)
    tree = MCTS(MCTSConfig(dirichlet_epsilon=0.0, reuse_tree=False), np.random.default_rng(0))
    tree.set_root(s)
    tree.search(RolloutEvaluator(1, 0), 100)
    assert action_to_str(tree.select_action(0.0), 6) == "a1"


def test_spec_wizard_and_pipeline(tmp_path):
    spec = get_game("reversi")
    assert spec.symmetry == "dihedral" and spec.passes and spec.input_planes == 3 and spec.num_actions(8) == 64
    knowledge = {**build_knowledge([], "here"), "hardware": {"cuda": False, "mps": False}}
    r = advisor.wizard({"goal": "casual", "game": "reversi", "board_size": 8, "hours": 2, "device": "cpu"}, knowledge)
    validate(config_from_dict(r["values"]))
    from hexzero.pipeline import AlphaZeroPipeline
    overrides = [
        f"runs_dir={tmp_path.as_posix()}", "run_name=rv", "tensorboard=false", "game.name=reversi",
        "game.board_size=6", "model.channels=8", "model.blocks=1",
        "mcts.num_simulations=8", "mcts.fast_simulations=4", "mcts.full_search_prob=1.0",
        "selfplay.games_per_iteration=4", "selfplay.concurrent_games=4", "selfplay.num_workers=0",
        "train.iterations=2", "train.batch_size=16", "train.min_replay_size=8", "train.warmup_steps=1",
        "eval.every=0",
    ]
    AlphaZeroPipeline(load_config(None, overrides)).run()
    rows = [json.loads(line) for line in open(tmp_path / "rv" / "metrics.jsonl")]
    assert [r["iteration"] for r in rows] == [0, 1] and "train/loss" in rows[-1]
    env = json.loads((tmp_path / "rv" / "environment.json").read_text())["sessions"]
    assert len(env) == 1 and env[0]["start_iteration"] == 0 and env[0]["torch"] and env[0]["hexalphazero"]
    from hexzero.agent import AlphaZeroAgent
    agent = AlphaZeroAgent.from_checkpoint(tmp_path / "rv" / "checkpoints" / "latest.pt", simulations=4, device="cpu")
    s = agent.new_game()
    assert s.game == "reversi" and agent.select_action(s) in s.legal_actions()
