import json

import numpy as np
import torch

from hexzero.agent import AlphaZeroAgent
from hexzero.config import ModelConfig, load_config, parse_override
from hexzero.evaluator import NeuralEvaluator
from hexzero.games.hex import HexState
from hexzero.network import HexNet
from hexzero.pipeline import AlphaZeroPipeline
from hexzero.replay_buffer import ReplayBuffer
from hexzero.selfplay import play_games
from hexzero.trainer import compute_loss


def test_network_is_size_agnostic():
    model = HexNet(ModelConfig(channels=16, blocks=2)).eval()
    for n in (3, 7, 11):
        logits, value = model(torch.zeros(2, 3, n, n))
        assert logits.shape == (2, n * n) and value.shape == (2,)


def test_replay_buffer_ring_and_augmentation(tmp_path):
    buf = ReplayBuffer(10, 3)
    planes = np.zeros((15, 2, 3, 3), np.int8)
    planes[:, 0, 0, 0] = 1
    policy = np.zeros((15, 9), np.float32)
    policy[:, 0] = 1
    buf.add(planes, policy, np.arange(15, dtype=np.float32), 0)
    assert len(buf) == 10 and buf.total_added == 15
    assert set(buf.value[: len(buf)]) == set(range(5, 15))
    p, pi, v = buf.sample(64, np.random.default_rng(0), augment=True)
    # stone and policy mass must move together under the 180-degree rotation
    for k in range(64):
        cell = int(np.flatnonzero(p[k, 0].flatten())[0])
        assert pi[k, cell] == 1.0
    buf.save(tmp_path / "b.npz")
    other = ReplayBuffer(10, 3)
    other.load(tmp_path / "b.npz")
    assert sorted(other.value[: len(other)]) == sorted(buf.value[: len(buf)])


def test_selfplay_produces_consistent_samples():
    cfg = load_config(None, ["game.board_size=4", "mcts.num_simulations=16", "mcts.fast_simulations=4",
                             "mcts.full_search_prob=0.5", "selfplay.concurrent_games=4"])
    model = HexNet(ModelConfig(channels=8, blocks=1))
    res = play_games(cfg, NeuralEvaluator(model), 6, np.random.default_rng(0))
    assert res.games == 6
    assert len(res.value) == len(res.policy) == len(res.planes) > 0
    assert np.allclose(res.policy.sum(1), 1, atol=1e-5)
    assert set(np.unique(res.value)) <= {-1.0, 1.0}
    # policy mass is only on empty cells
    occupied = (res.planes[:, 0] + res.planes[:, 1]).reshape(len(res.value), -1) > 0
    assert np.all(res.policy[occupied] == 0)


def test_loss_decreases_when_overfitting():
    torch.manual_seed(0)
    model = HexNet(ModelConfig(channels=16, blocks=1))
    planes = torch.zeros(8, 2, 3, 3, dtype=torch.int8)
    pi = torch.zeros(8, 9)
    pi[:, 4] = 1
    v = torch.ones(8)
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    first = None
    for _ in range(50):
        loss = compute_loss(model, planes, pi, v).total
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2 * first


def test_override_parsing():
    assert parse_override("mcts.c_puct_init=2.5") == {"mcts": {"c_puct_init": 2.5}}
    cfg = load_config(None, ["eval.gating=true", "run_name=abc"])
    assert cfg.eval.gating is True and cfg.run_name == "abc"


def test_pipeline_end_to_end_and_resume(tmp_path):
    overrides = [
        f"runs_dir={tmp_path.as_posix()}", "run_name=smoke", "tensorboard=false",
        "game.board_size=4", "model.channels=8", "model.blocks=1",
        "mcts.num_simulations=16", "mcts.fast_simulations=4", "mcts.full_search_prob=1.0",
        "selfplay.games_per_iteration=6", "selfplay.concurrent_games=6",
        "train.iterations=2", "train.batch_size=16", "train.min_replay_size=8", "train.warmup_steps=2",
        "eval.every=2", "eval.games=4", "eval.simulations=8", "eval.baseline_simulations=8",
    ]
    AlphaZeroPipeline(load_config(None, overrides)).run()
    run = tmp_path / "smoke"
    rows = [json.loads(line) for line in open(run / "metrics.jsonl")]
    assert [r["iteration"] for r in rows] == [0, 1]
    assert "train/loss" in rows[-1] and "eval/vs_rollout_score" in rows[-1]
    assert (run / "checkpoints" / "best.pt").exists()

    AlphaZeroPipeline(load_config(None, overrides[:-5] + ["train.iterations=3", "eval.every=0"]),
                      resume=True).run()
    rows = [json.loads(line) for line in open(run / "metrics.jsonl")]
    assert [r["iteration"] for r in rows] == [0, 1, 2]

    agent = AlphaZeroAgent.from_checkpoint(run / "checkpoints" / "latest.pt", simulations=8, device="cpu")
    s = HexState(4)
    assert s.board[agent.select_action(s)] == 0
    machine = agent.as_engine_machine()
    assert machine(s.to_2d(), [divmod(a, 4) for a in s.legal_actions()]) in [divmod(a, 4) for a in range(16)]


def test_resumed_trainer_follows_new_schedule_length():
    from hexzero.config import TrainConfig
    from hexzero.trainer import Trainer
    model = HexNet(ModelConfig(channels=8, blocks=1))
    cfg = TrainConfig(warmup_steps=0, lr=1e-2, min_lr=1e-4)
    short = Trainer(model, cfg, torch.device("cpu"), total_steps_hint=100)
    short.step = 100
    longer = Trainer(model, cfg, torch.device("cpu"), total_steps_hint=1000)
    longer.load_state_dict(short.state_dict())
    assert longer.step == 100
    assert longer.lr_at(longer.step) > 0.9 * cfg.lr  # not stuck at min_lr after resuming a longer run


def test_replay_buffer_empty_window_falls_back_to_all_samples():
    buf = ReplayBuffer(8, 3)
    buf.add(np.zeros((4, 2, 3, 3), np.int8), np.full((4, 9), 1 / 9, np.float32), np.zeros(4, np.float32), 0)
    planes, _, _ = buf.sample(5, np.random.default_rng(0), indices=buf.valid_indices(min_iteration=10))
    assert planes.shape[0] == 5


def test_cli_reports_config_mistakes_without_traceback(capsys):
    import pytest
    from hexzero.cli import main
    with pytest.raises(SystemExit) as exc:
        main(["train", "--set", "mcts.no_such_key=1"])
    assert str(exc.value.code).startswith("error: unknown config key")


def test_evaluator_evaluates_each_distinct_position_once():
    model = HexNet(ModelConfig(channels=8, blocks=1)).eval()
    seen = []
    forward = model.forward

    def counting(x):
        seen.append(len(x))
        return forward(x)

    model.forward = counting
    a, b = HexState(5), HexState(5)
    b.play(12)
    ev = NeuralEvaluator(model, "cpu", cache_size=0)
    priors, values = ev.evaluate([a, b, a.copy(), b.copy()])
    assert seen == [2]
    assert np.allclose(priors[0], priors[2]) and np.allclose(priors[1], priors[3])
    assert values[0] == values[2] and values[1] == values[3]
    assert priors[1][12] == 0 and np.isclose(priors[1].sum(), 1.0)


def test_replay_buffer_snapshot_is_independent(tmp_path):
    buf = ReplayBuffer(4, 3)
    buf.add(np.zeros((3, 2, 3, 3), np.int8), np.full((3, 9), 1 / 9, np.float32),
            np.array([1, 2, 3], np.float32), 0)
    snap = buf.snapshot()
    buf.add(np.zeros((2, 2, 3, 3), np.int8), np.full((2, 9), 1 / 9, np.float32),
            np.array([4, 5], np.float32), 1)
    ReplayBuffer.write(tmp_path / "b.npz", snap)
    other = ReplayBuffer(4, 3)
    other.load(tmp_path / "b.npz")
    assert other.value[:len(other)].tolist() == [1, 2, 3]
