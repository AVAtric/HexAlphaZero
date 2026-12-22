import numpy as np
import torch

from hexzero.config import MCTSConfig, ModelConfig
from hexzero.evaluator import NeuralEvaluator, RolloutEvaluator, UniformEvaluator
from hexzero.games.hex import HexState, str_to_action
from hexzero.mcts import MCTS, batched_search
from hexzero.network import HexNet


def _cfg(**kw):
    cfg = MCTSConfig(dirichlet_epsilon=0.0)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _position_with_winning_move():
    # X (player +1, left-right) has A2 B2 C2 D2 on a 5x5 board and needs E2.
    s = HexState(5)
    for x, o in (("a2", "a4"), ("b2", "b4"), ("c2", "c4"), ("d2", "e5")):
        s.play(str_to_action(x, 5))
        s.play(str_to_action(o, 5))
    return s


def test_finds_immediate_win():
    s = _position_with_winning_move()
    for batch in (1, 8):
        tree = MCTS(_cfg(leaf_batch_size=batch), np.random.default_rng(0))
        tree.set_root(s)
        tree.search(UniformEvaluator(), 200)
        move = tree.select_action(0.0)
        assert move in (str_to_action("e2", 5), str_to_action("e1", 5))  # both complete the chain
        assert s.copy().play(move).winner == 1
        assert tree.root_value() > 0.5


def test_blocks_opponent_win():
    # X has A1 B1 C1 D1 along the top row: E1 is the single winning cell, O must block it.
    s = HexState(5)
    for x, o in (("a1", "a4"), ("b1", "b4"), ("c1", "c4"), ("d1", "e5")):
        s.play(str_to_action(x, 5))
        s.play(str_to_action(o, 5))
    s.play(str_to_action("a5", 5))
    assert s.to_play == -1
    tree = MCTS(_cfg(), np.random.default_rng(0))
    tree.set_root(s)
    tree.search(RolloutEvaluator(4, seed=0), 400)
    assert tree.select_action(0.0) == str_to_action("e1", 5)


def test_visit_counts_match_simulations_and_virtual_loss_is_released():
    s = HexState(5)
    trees = [MCTS(_cfg(leaf_batch_size=8), np.random.default_rng(i)) for i in range(4)]
    for t in trees:
        t.set_root(s)
    batched_search(trees, UniformEvaluator(), [64, 32, 100, 7], [True, False, True, False])
    for t, n in zip(trees, [64, 32, 100, 7]):
        assert int(round(t.root.N.sum())) == n
        assert abs(t.visit_policy().sum() - 1.0) < 1e-5

        def check(node):
            if node is None or not node.expanded:
                return
            assert np.all(node.N >= 0)
            assert np.all(np.abs(node.W) <= node.N + 1e-9)
            assert not node.pending
            for c in node.children:
                check(c)

        check(t.root)


def test_tree_reuse_keeps_subtree():
    s = HexState(5)
    t = MCTS(_cfg(), np.random.default_rng(0))
    t.set_root(s)
    t.search(UniformEvaluator(), 100)
    a = t.select_action(0.0)
    visits = t.root.N[list(t.root.actions).index(a)]
    t.advance(a)
    assert t.root.expanded and abs(t.root.N.sum() - (visits - 1)) < 1e-6


def test_neural_evaluator_masks_and_orients():
    model = HexNet(ModelConfig(channels=16, blocks=1))
    with torch.no_grad():  # make the policy non-uniform
        model.policy_head[-1].bias.fill_(0.0)
        model.policy_head[-1].weight.normal_()
    ev = NeuralEvaluator(model, "cpu", cache_size=10)
    s = HexState(4)
    s.play(5)
    priors, values = ev.evaluate([s])
    assert priors.shape == (1, 16)
    assert priors[0, 5] == 0.0
    assert abs(priors[0].sum() - 1) < 1e-5
    assert -1 <= values[0] <= 1
    priors2, _ = ev.evaluate([s])
    assert ev.cache_hits == 1 and np.allclose(priors, priors2)


def test_search_player_beats_random_player():
    from hexzero.arena import Player, play_match
    res = play_match(Player("mcts", RolloutEvaluator(1, seed=0), 100), Player("random", None, 0),
                     MCTSConfig(), board_size=5, num_games=10, opening_moves=0, seed=0)
    assert res.games == 10 and res.score >= 0.9
