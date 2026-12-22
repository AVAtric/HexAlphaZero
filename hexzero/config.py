"""Typed configuration loaded from TOML files with ``section.key=value`` overrides."""
from __future__ import annotations

import ast
import dataclasses
import json
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class GameConfig:
    name: str = "hex"                # hex | checkers (see hexzero/games.py)
    board_size: int = 7


@dataclass
class ModelConfig:
    channels: int = 48
    blocks: int = 5
    se_ratio: int = 4            # squeeze-excitation reduction (0 disables SE / global pooling)
    policy_channels: int = 32
    value_channels: int = 32
    value_hidden: int = 128
    input_planes: int = 3            # set from the game: network input planes
    policy_planes: int = 1           # set from the game: policy outputs per square


@dataclass
class MCTSConfig:
    num_simulations: int = 160       # visits per "full" search
    fast_simulations: int = 32       # visits per "fast" search (playout cap randomisation)
    full_search_prob: float = 0.25   # probability of a full search; only full searches become training data
    c_puct_init: float = 1.25
    c_puct_base: float = 19652.0
    fpu_reduction: float = 0.25      # first-play urgency reduction for unvisited children
    root_fpu_reduction: float = 0.0
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    leaf_batch_size: int = 8         # leaves gathered per tree per NN call (virtual loss)
    virtual_loss: float = 1.0
    reuse_tree: bool = True


@dataclass
class SelfPlayConfig:
    games_per_iteration: int = 128
    concurrent_games: int = 16       # games advanced in lock-step per process (batched NN inference)
    num_workers: int = -1            # -1 = auto (processes on CPU, in-process on GPU); 0 = in-process
    temperature: float = 1.0
    temperature_moves: int = 8       # moves played with ``temperature``; afterwards the most-visited move
    value_target_q_weight: float = 0.0  # blend game outcome with root Q for the value target
    nn_cache_size: int = 200_000
    save_games: int = 16             # self-play games per iteration stored for review in the GUI


@dataclass
class TrainConfig:
    iterations: int = 200
    batch_size: int = 256
    optimizer: str = "adamw"         # adamw | sgd
    lr: float = 2e-3
    min_lr: float = 1e-4
    lr_schedule: str = "cosine"      # cosine | constant
    warmup_steps: int = 50
    momentum: float = 0.9
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    value_loss_weight: float = 1.0
    replay_capacity: int = 200_000
    replay_window_iterations: int = 0  # >0: additionally keep only the last N iterations of data
    min_replay_size: int = 2048
    sample_reuse: float = 4.0        # expected number of times each new sample is trained on
    steps_per_iteration: int = 0     # >0 overrides sample_reuse
    augment: bool = True             # random symmetries of the game (Hex: 180-degree rotations)
    checkpoint_keep: int = 5
    checkpoint_milestone_every: int = 10  # iter_* snapshots at multiples of this are kept forever (0 = off)


@dataclass
class EvalConfig:
    every: int = 5                   # evaluate every N iterations (0 disables)
    games: int = 40
    simulations: int = 100
    opening_moves: int = 2           # random opening moves, each opening is played with both colours
    gating: bool = False             # AlphaGo-Zero-style gating: self-play only with the accepted best net
    gating_threshold: float = 0.55
    baseline: str = "rollout"        # rollout | none
    baseline_simulations: int = 400


@dataclass
class Config:
    run_name: str = "hex7"
    runs_dir: str = "runs"
    seed: int = 0
    device: str = "auto"             # auto | cpu | cuda | mps
    torch_threads: int = 0           # 0 = PyTorch default
    tensorboard: bool = True
    game: GameConfig = field(default_factory=GameConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    mcts: MCTSConfig = field(default_factory=MCTSConfig)
    selfplay: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.runs_dir) / self.run_name

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _apply(obj: Any, values: dict[str, Any], prefix: str = "") -> None:
    for key, value in values.items():
        if not hasattr(obj, key):
            raise KeyError(f"unknown config key '{prefix}{key}'")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current):
            if not isinstance(value, dict):
                raise TypeError(f"config section '{prefix}{key}' must be a table")
            _apply(current, value, f"{prefix}{key}.")
        else:
            setattr(obj, key, _coerce(value, current, f"{prefix}{key}"))


def _coerce(value: Any, current: Any, name: str) -> Any:
    if isinstance(current, bool):
        if isinstance(value, str):
            low = value.lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
            raise ValueError(f"{name}: expected a boolean, got {value!r}")
        return bool(value)
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return str(value) if not isinstance(value, str) else value


META_SECTION = "meta"  # template metadata (description, wizard answers, ...): not part of the configuration


def strip_meta(values: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in values.items() if k != META_SECTION}


def config_from_dict(values: dict[str, Any]) -> Config:
    cfg = Config()
    _apply(cfg, strip_meta(values))
    sync_game(cfg)
    return cfg


def sync_game(cfg: Config) -> None:
    """Derive the network's input and output shape from the game (not user settings)."""
    from .games import get_game
    spec = get_game(cfg.game.name)
    cfg.model.input_planes = spec.input_planes
    cfg.model.policy_planes = spec.policy_planes


def parse_override(text: str) -> dict[str, Any]:
    """``"mcts.num_simulations=200"`` -> ``{"mcts": {"num_simulations": 200}}``."""
    if "=" not in text:
        raise ValueError(f"override must look like section.key=value, got {text!r}")
    path, raw = text.split("=", 1)
    try:
        value: Any = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        value = raw
    out: dict[str, Any] = {}
    node = out
    parts = path.strip().split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value
    return out


def load_config(path: str | os.PathLike | None = None, overrides: list[str] | None = None) -> Config:
    """Defaults <- TOML file (or the ``config.json`` stored in a run directory) <- overrides."""
    cfg = Config()
    if path is not None:
        with open(path, "rb") as fh:
            data = json.load(fh) if str(path).lower().endswith(".json") else tomllib.load(fh)
        _apply(cfg, strip_meta(data))
    for item in overrides or []:
        _apply(cfg, parse_override(item))
    validate(cfg)
    return cfg


DEVICES = ("auto", "cpu", "cuda", "mps")


def validate(cfg: Config) -> None:
    """Reject settings that would crash or silently never work (e.g. a replay buffer that can never
    reach the size at which training starts)."""
    from .games import get_game
    t, sp, mc, ev, m = cfg.train, cfg.selfplay, cfg.mcts, cfg.eval, cfg.model
    spec = get_game(cfg.game.name)
    if spec.name == "hex" and not 2 <= cfg.game.board_size <= 26:
        raise ValueError("game.board_size must be in [2, 26]")
    if spec.name != "hex":
        spec.check_size(cfg.game.board_size)
    sync_game(cfg)
    if cfg.device not in DEVICES and not cfg.device.startswith("cuda:"):
        raise ValueError(f"device must be one of {', '.join(DEVICES)}")
    if not cfg.run_name or any(ch in cfg.run_name for ch in "/\\:") or cfg.run_name.startswith("."):
        raise ValueError("run_name must be a plain name (no '/', '\\', ':' and not starting with '.')")
    checks = [
        (m.channels >= 1 and m.blocks >= 1, "model.channels and model.blocks must be >= 1"),
        (m.se_ratio >= 0, "model.se_ratio must be >= 0"),
        (min(m.policy_channels, m.value_channels, m.value_hidden) >= 1, "model head sizes must be >= 1"),
        (t.iterations >= 1, "train.iterations must be >= 1"),
        (t.batch_size >= 1, "train.batch_size must be >= 1"),
        (t.lr > 0 and 0 <= t.min_lr <= t.lr, "train.lr must be > 0 and 0 <= train.min_lr <= train.lr"),
        (t.warmup_steps >= 0, "train.warmup_steps must be >= 0"),
        (t.weight_decay >= 0 and t.grad_clip >= 0, "train.weight_decay and train.grad_clip must be >= 0"),
        (t.min_replay_size >= 1, "train.min_replay_size must be >= 1"),
        (t.replay_capacity >= t.min_replay_size,
         "train.replay_capacity must be >= train.min_replay_size, otherwise training never starts"),
        (t.sample_reuse > 0 or t.steps_per_iteration > 0,
         "train.sample_reuse must be > 0 (or set train.steps_per_iteration)"),
        (t.checkpoint_keep >= 1, "train.checkpoint_keep must be >= 1"),
        (sp.games_per_iteration >= 1 and sp.concurrent_games >= 1,
         "selfplay.games_per_iteration and selfplay.concurrent_games must be >= 1"),
        (sp.num_workers >= -1, "selfplay.num_workers must be -1 (automatic), 0 (in-process) or more"),
        (sp.temperature >= 0 and sp.temperature_moves >= 0, "selfplay temperature settings must be >= 0"),
        (0 <= sp.value_target_q_weight <= 1, "selfplay.value_target_q_weight must be in [0, 1]"),
        (mc.c_puct_init > 0 and mc.c_puct_base > 0, "mcts.c_puct_init and mcts.c_puct_base must be > 0"),
        (mc.dirichlet_alpha > 0 and 0 <= mc.dirichlet_epsilon <= 1,
         "mcts.dirichlet_alpha must be > 0 and mcts.dirichlet_epsilon in [0, 1]"),
        (ev.every >= 0 and ev.games >= 1 and ev.simulations >= 1, "eval.every >= 0, eval.games and eval.simulations >= 1"),
        (0 <= ev.gating_threshold <= 1, "eval.gating_threshold must be in [0, 1]"),
        (ev.baseline_simulations >= 1 and ev.opening_moves >= 0, "eval.baseline_simulations >= 1, eval.opening_moves >= 0"),
    ]
    for ok, message in checks:
        if not ok:
            raise ValueError(message)
    if cfg.mcts.num_simulations < 1 or cfg.mcts.fast_simulations < 1:
        raise ValueError("simulation counts must be >= 1")
    if not 0.0 <= cfg.mcts.full_search_prob <= 1.0:
        raise ValueError("mcts.full_search_prob must be in [0, 1]")
    if cfg.mcts.leaf_batch_size < 1:
        raise ValueError("mcts.leaf_batch_size must be >= 1")
    if cfg.train.optimizer not in ("adamw", "sgd"):
        raise ValueError("train.optimizer must be 'adamw' or 'sgd'")
    if cfg.train.lr_schedule not in ("cosine", "constant"):
        raise ValueError("train.lr_schedule must be 'cosine' or 'constant'")
    if cfg.eval.baseline not in ("rollout", "none"):
        raise ValueError("eval.baseline must be 'rollout' or 'none'")
