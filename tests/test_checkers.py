"""Checkers rules, its fit into the generic AlphaZero code, and the game registry."""
import json
import random

import numpy as np
import pytest

from hexzero import advisor
from hexzero.arena import Player, play_match
from hexzero.games.checkers import (KING, QUIET_PLIES, CheckersState, action_source, action_target, action_to_str,
                                    max_plies, parse_square, square_name, str_to_action)
from hexzero.config import Config, MCTSConfig, config_from_dict, load_config, validate
from hexzero.evaluator import RolloutEvaluator
from hexzero.games import GAMES, game_of, get_game
from hexzero.learning import build_knowledge, size_key
from hexzero.mcts import MCTS


def position(pieces: dict[str, int], size: int = 8, to_play: int = 1) -> CheckersState:
    board = [0] * (size * size)
    for name, value in pieces.items():
        board[parse_square(name, size)] = value
    return CheckersState.from_board(board, to_play, size)


def moves(state: CheckersState) -> set[str]:
    return {action_to_str(a, state.size) for a in state.legal_actions()}


# ------------------------------------------------------------------ rules
@pytest.mark.parametrize("size,men", [(6, 6), (8, 12), (10, 20)])
def test_initial_position(size, men):
    s = CheckersState(size)
    assert sum(v == 1 for v in s.board) == men and sum(v == -1 for v in s.board) == men
    assert all(sum(divmod(i, size)) % 2 == 1 for i, v in enumerate(s.board) if v)
    assert s.to_play == 1 and not s.is_terminal()
    if size == 8:
        assert moves(s) == {"a3-b4", "c3-b4", "c3-d4", "e3-d4", "e3-f4", "g3-f4", "g3-h4"}


def test_capture_is_compulsory():
    s = position({"c3": 1, "d4": -1, "g3": 1})
    assert moves(s) == {"c3xe5"}


def test_men_move_forward_kings_both_ways():
    assert moves(position({"d4": 1, "h8": -1})) == {"d4-c5", "d4-e5"}
    assert moves(position({"d4": KING, "h8": -1})) == {"d4-c5", "d4-e5", "d4-c3", "d4-e3"}
    assert moves(position({"e5": -1, "a1": 1}, to_play=-1)) == {"e5-d4", "e5-f4"}


def test_multi_jump_is_played_by_the_same_player():
    s = position({"c3": 1, "d4": -1, "d6": -1, "h8": -1})
    s.play(str_to_action("c3xe5", 8))
    assert s.to_play == 1 and s.chain == parse_square("e5", 8)
    assert moves(s) == {"e5xc7"}
    s.play(str_to_action("e5xc7", 8))
    assert s.to_play == -1 and s.chain == -1
    assert s.board[parse_square("d4", 8)] == 0 and s.board[parse_square("d6", 8)] == 0


def test_promotion_ends_the_move():
    # the man reaches row 8 by a capture; as a king it could capture again, but its move ends
    s = position({"b6": 1, "c7": -1, "e7": -1, "a1": -1})
    s.play(str_to_action("b6xd8", 8))
    assert s.board[parse_square("d8", 8)] == KING
    assert s.to_play == -1 and s.chain == -1


def test_no_moves_loses():
    s = position({"a1": 1, "b2": -1, "c3": -1}, to_play=1)
    assert s.is_terminal() and s.winner == -1 and s.terminal_value() == 1.0 * -1 * 1
    s = position({"c3": 1, "d4": -1}, to_play=1)
    s.play(str_to_action("c3xe5", 8))
    assert s.is_terminal() and s.winner == 1
    assert s.terminal_value() == -1.0  # the player to move (blue) has lost


def test_quiet_moves_draw():
    s = position({"a1": KING, "h8": -KING})
    s.quiet = QUIET_PLIES - 2
    s.play(str_to_action("a1-b2", 8))
    assert not s.is_terminal()
    s.play(str_to_action("h8-g7", 8))
    assert s.is_terminal() and s.winner == 0 and s.terminal_value() == 0.0
    s = position({"c3": 1, "h8": -KING})
    s.quiet = QUIET_PLIES - 1
    s.play(str_to_action("c3-d4", 8))  # a man move resets the count
    assert not s.is_terminal() and s.quiet == 0


def test_random_games_end_and_stay_consistent():
    rng = random.Random(1)
    for size in (6, 8):
        for _ in range(20):
            s = CheckersState(size)
            while not s.is_terminal():
                legal = s.legal_actions()
                assert legal and all(s.board[action_source(a, size)] * s.to_play > 0 for a in legal)
                s.play(rng.choice(legal))
            assert s.num_moves <= max_plies(size)
            assert s.winner in (-1, 0, 1)


def test_illegal_moves_raise():
    s = CheckersState(8)
    with pytest.raises(ValueError):
        s.play(0)  # a8 has no piece
    with pytest.raises(ValueError):
        str_to_action("a3-a5", 8)  # not diagonal
    with pytest.raises(ValueError):
        CheckersState(7)


def test_notation_round_trip():
    for size in (6, 8, 10):
        for cell in range(size * size):
            assert parse_square(square_name(cell, size), size) == cell
        s = CheckersState(size)
        for a in s.legal_actions():
            assert str_to_action(action_to_str(a, size), size) == a
            assert action_target(a, size) != action_source(a, size)


# ------------------------------------------------------------------ canonical form
def test_canonical_policy_permutation_is_an_involution():
    s = CheckersState(8)
    s.play(s.legal_actions()[0])  # blue to move
    p = np.arange(s.num_actions, dtype=np.float32)
    assert np.array_equal(s.policy_to_canonical(s.policy_from_canonical(p)), p)


def test_canonical_view_is_the_same_for_both_sides():
    """A position and its colour-swapped, rotated twin look identical to the network, and their
    legal moves map onto each other."""
    rng = random.Random(3)
    s = CheckersState(8)
    for _ in range(9):
        s.play(rng.choice(s.legal_actions()))
    twin_board = [-v for v in reversed(s.board)]
    twin = CheckersState.from_board(twin_board, -s.to_play, 8)
    assert np.array_equal(s.encode(), twin.encode())
    assert np.array_equal(s.policy_to_canonical(s.legal_mask()), twin.policy_to_canonical(twin.legal_mask()))


def test_encode_marks_the_piece_that_must_continue():
    s = position({"c3": 1, "d4": -1, "d6": -1, "h8": -1})
    s.play(str_to_action("c3xe5", 8))
    planes = s.encode()
    assert planes.shape == (5, 8, 8) and planes.dtype == np.int8
    assert planes[4].sum() == 1 and planes[4].flat[parse_square("e5", 8)] == 1


# ------------------------------------------------------------------ search and generic code
def test_mcts_backs_up_through_a_multi_jump():
    """Black to move wins at once with a double jump: the search must value it from Black's side."""
    s = position({"c3": 1, "d4": -1, "d6": -1})
    tree = MCTS(MCTSConfig(dirichlet_epsilon=0.0, reuse_tree=False), np.random.default_rng(0))
    tree.set_root(s)
    tree.search(RolloutEvaluator(1, 0), 60)
    assert tree.root_value() > 0.9
    assert action_to_str(tree.select_action(0.0), 8) == "c3xe5"


def test_arena_counts_draws_half():
    rnd = Player("random", None, 0)
    result = play_match(rnd, rnd, MCTSConfig(), 6, 8, opening_moves=0, seed=0, game="checkers")
    assert result.games == 8
    assert result.score == pytest.approx((result.wins + 0.5 * result.draws) / 8)


def test_registry_and_old_files_default_to_hex():
    assert set(GAMES) == {"hex", "checkers", "chess"}
    assert game_of({}) == "hex" and game_of({"game": {"name": "checkers"}}) == "checkers"
    cfg = config_from_dict({"game": {"board_size": 7}})
    assert cfg.game.name == "hex" and cfg.model.input_planes == 3 and cfg.model.policy_planes == 1
    cfg = config_from_dict({"game": {"name": "checkers", "board_size": 8}})
    spec = get_game("checkers")
    assert (cfg.model.input_planes, cfg.model.policy_planes) == (spec.input_planes, spec.policy_planes) == (6, 8)
    validate(cfg)
    bad = config_from_dict({"game": {"name": "checkers", "board_size": 7}})
    with pytest.raises(ValueError):
        validate(bad)


def test_size_key_separates_the_games():
    assert size_key({"game": {"board_size": 7}}) == "7"
    assert size_key({"game": {"name": "checkers", "board_size": 8}}) == "checkers8"


def test_wizard_plans_a_checkers_run():
    knowledge = {**build_knowledge([], "here"), "hardware": {"cuda": False, "mps": False}}
    r = advisor.wizard({"goal": "casual", "game": "checkers", "board_size": 8, "hours": 2, "device": "cpu"}, knowledge)
    values = r["values"]
    assert values["game"]["name"] == "checkers" and values["game"]["board_size"] == 8
    validate(config_from_dict(values))


def test_tiny_checkers_pipeline_and_resume(tmp_path):
    from hexzero.pipeline import AlphaZeroPipeline
    overrides = [
        f"runs_dir={tmp_path.as_posix()}", "run_name=ck", "tensorboard=false", "game.name=checkers",
        "game.board_size=6", "model.channels=8", "model.blocks=1",
        "mcts.num_simulations=8", "mcts.fast_simulations=4", "mcts.full_search_prob=1.0",
        "selfplay.games_per_iteration=4", "selfplay.concurrent_games=4", "selfplay.num_workers=0",
        "train.iterations=1", "train.batch_size=16", "train.min_replay_size=8", "train.warmup_steps=1",
        "eval.every=0",
    ]
    AlphaZeroPipeline(load_config(None, overrides)).run()
    AlphaZeroPipeline(load_config(None, overrides[:-1] + ["train.iterations=2", "eval.every=0"]), resume=True).run()
    rows = [json.loads(line) for line in open(tmp_path / "ck" / "metrics.jsonl")]
    assert [r["iteration"] for r in rows] == [0, 1]
    assert "selfplay/draw_rate" in rows[-1]
    from hexzero.agent import AlphaZeroAgent
    agent = AlphaZeroAgent.from_checkpoint(tmp_path / "ck" / "checkpoints" / "latest.pt", simulations=4, device="cpu")
    s = agent.new_game()
    assert s.game == "checkers" and agent.select_action(s) in s.legal_actions()
    # a Hex run cannot resume a Checkers run
    with pytest.raises(Exception):
        AlphaZeroPipeline(load_config(None, [o for o in overrides if o != "game.name=checkers"]), resume=True).run()


def test_default_config_is_hex():
    assert Config().game.name == "hex"
