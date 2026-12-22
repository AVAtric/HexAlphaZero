"""Training templates: TOML files in ``<project>/templates`` that describe a training run.

A template is a configuration (see :mod:`hexzero.config`) plus an optional ``[meta]`` table with a
description, the answers given in the wizard and whether the learning engine may adapt it.
Base templates ship with the project and are read-only; user templates can be created, copied,
edited and deleted. A template that a running training run was started from cannot be deleted.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import tomllib
from pathlib import Path
from typing import Any

from .config import META_SECTION, Config, config_from_dict, validate
from .games import GAME_MODULES, GAMES
from .runtime import BASE_TEMPLATES_DIR
from .fileio import replace_file

TEMPLATES_DIR = "templates"
LEGACY_DIR = "configs"                # name of the folder before version 0.3


def _base_templates(directory: Path) -> tuple[str, ...]:
    """The shipped templates (one ``.toml`` per template in ``hexzero/base_templates``): ``smoke``
    first, then by game in the order of the game chooser and by board size. A new game adds its
    templates by adding files."""
    def order(name: str):
        game = name.rstrip("0123456789")
        size = name[len(game):]
        rank = GAME_MODULES.index(game) if game in GAME_MODULES else len(GAME_MODULES)
        return (name != "smoke", rank, game, int(size) if size else 0)
    return tuple(sorted((p.stem for p in Path(directory).glob("*.toml")), key=order))


BASE_TEMPLATES = _base_templates(BASE_TEMPLATES_DIR)
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")


class TemplateError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ----------------------------------------------------------------------------- schema
def _f(label: str, help: str, level: str = "advanced", **kw) -> dict:
    return {"label": label, "help": help, "level": level, **kw}


# One entry per configuration value: label and help text for the editor, "basic" values are shown
# by default, "advanced" ones on request. Every field of Config must be listed (checked in tests).
SCHEMA: dict[str, dict] = {
    "run_name": _f("Run name", "Default name of a run started from this template; the run is stored in "
                   "runs/<run name>.", "basic"),
    "device": _f("Training device", "Where the network is trained. 'auto' picks an NVIDIA GPU (cuda), "
                 "then the Apple GPU (mps), then the CPU. Self-play uses CPU worker processes unless the "
                 "device is cuda.", "basic", choices=["auto", "cpu", "mps", "cuda"]),
    "game.name": _f("Game", "The game the agent learns: " + ", ".join(g.title for g in GAMES.values())
                    + ". Fixed for a run.", "basic", choices=list(GAMES)),
    "game.board_size": _f("Board size", "Board size (n x n). Hex: 3 to 19; training cost grows steeply "
                          "with the size: 5 learns in minutes, 7 in an hour or two, 9 and larger need a "
                          "GPU and much longer. Checkers: 6, 8 (the standard board) or 10. Chess: 8, or 6 "
                          "for Los Alamos chess (no bishops, no castling), which learns much faster.", "basic",
                          min=3, max=19, unit="cells"),
    "model.blocks": _f("Residual blocks", "Depth of the network. More blocks can represent stronger play "
                       "but every position costs more to evaluate.", "basic", min=1, max=40),
    "model.channels": _f("Channels", "Width of the network (filters per layer). Cost grows with the "
                         "square of this value.", "basic", min=8, max=512, step=8),
    "mcts.num_simulations": _f("Simulations per move", "Search budget of a full search in self-play. "
                               "More simulations give better training targets but slower self-play.",
                               "basic", min=1, max=5000),
    "selfplay.games_per_iteration": _f("Games per iteration", "Self-play games generated before each "
                                       "training phase.", "basic", min=1, max=10000),
    "train.iterations": _f("Iterations", "Number of self-play + training cycles. The learning rate "
                           "decays over this many iterations, so it also shapes the schedule.", "basic",
                           min=1, max=100000),
    "eval.every": _f("Evaluate every", "Measure strength every N iterations (against the previous best "
                     "network and a fixed MCTS baseline). 0 disables evaluation. Evaluation costs time.",
                     "basic", min=0, max=1000, unit="iterations"),
    "train.lr": _f("Learning rate", "Peak learning rate. Too high makes training unstable (the software "
                   "lowers it automatically if the loss becomes invalid), too low makes it slow.",
                   "basic", min=1e-6, max=1.0, step="any"),

    "seed": _f("Random seed", "Seed for reproducible runs.", min=0),
    "torch_threads": _f("Torch threads", "CPU threads for PyTorch in the main process (0 = PyTorch "
                        "default).", min=0, max=256),
    "tensorboard": _f("TensorBoard logs", "Also write TensorBoard logs (needs the tensorboard package).",
                      type="bool"),
    "runs_dir": _f("Runs folder", "Folder that contains the runs, relative to the project."),
    "model.se_ratio": _f("SE ratio", "Squeeze-excitation reduction ratio; gives every layer a global view "
                         "of the board. 0 disables it.", min=0, max=64),
    "model.policy_channels": _f("Policy head channels", "Width of the policy head.", min=1, max=512),
    "model.value_channels": _f("Value head channels", "Width of the value head.", min=1, max=512),
    "model.value_hidden": _f("Value hidden units", "Hidden units of the value head.", min=1, max=4096),
    "model.input_planes": _f("Input planes", "Set from the game.", "derived"),
    "model.policy_planes": _f("Policy planes", "Set from the game.", "derived"),
    "mcts.fast_simulations": _f("Fast simulations", "Budget of a fast search (playout-cap randomisation): "
                                "cheap moves that are played but not used as training data.", min=1, max=5000),
    "mcts.full_search_prob": _f("Full search probability", "Share of moves searched with the full budget; "
                                "only those become training samples.", min=0.0, max=1.0, step=0.05),
    "mcts.c_puct_init": _f("c_puct", "Exploration constant of the search (higher explores more).",
                           min=0.01, max=10.0, step=0.05),
    "mcts.c_puct_base": _f("c_puct base", "Visit count at which exploration starts to grow (AlphaZero "
                           "schedule).", min=1.0, step="any"),
    "mcts.fpu_reduction": _f("FPU reduction", "Value penalty for unvisited moves below the root.",
                             min=0.0, max=2.0, step=0.05),
    "mcts.root_fpu_reduction": _f("Root FPU reduction", "Value penalty for unvisited moves at the root.",
                                  min=0.0, max=2.0, step=0.05),
    "mcts.dirichlet_alpha": _f("Dirichlet alpha", "Shape of the exploration noise at the root. Rule of "
                               "thumb: about 10 / number of legal moves.", min=0.001, max=10.0, step="any"),
    "mcts.dirichlet_epsilon": _f("Dirichlet epsilon", "Weight of the exploration noise at the root.",
                                 min=0.0, max=1.0, step=0.05),
    "mcts.leaf_batch_size": _f("Leaf batch", "Leaves collected per search step and evaluated together "
                               "(virtual loss).", min=1, max=256),
    "mcts.virtual_loss": _f("Virtual loss", "Penalty that spreads a leaf batch over different lines.",
                            min=0.0, max=10.0, step="any"),
    "mcts.reuse_tree": _f("Reuse search tree", "Keep the subtree of the played move for the next search.",
                          type="bool"),
    "selfplay.concurrent_games": _f("Concurrent games", "Games advanced together per process so the network "
                                    "evaluates positions in batches.", min=1, max=4096),
    "selfplay.num_workers": _f("Self-play workers", "-1 = automatic (CPU processes, or in-process on a "
                               "CUDA GPU), 0 = in-process, N = N worker processes.", min=-1, max=256),
    "selfplay.temperature": _f("Temperature", "Randomness of the moves at the start of a self-play game.",
                               min=0.0, max=5.0, step=0.1),
    "selfplay.temperature_moves": _f("Temperature moves", "Number of opening moves played with the "
                                     "temperature; afterwards the most visited move is played.", min=0, max=400),
    "selfplay.value_target_q_weight": _f("Value target Q weight", "Blend of the search value into the value "
                                         "target (0 = game result only).", min=0.0, max=1.0, step=0.05),
    "selfplay.nn_cache_size": _f("Evaluation cache", "Positions kept in the network evaluation cache.",
                                 min=0, step=1000),
    "selfplay.save_games": _f("Stored games", "Self-play games per iteration stored for the Game review "
                              "page.", min=0, max=10000),
    "train.batch_size": _f("Batch size", "Samples per optimisation step.", min=1, max=65536),
    "train.optimizer": _f("Optimizer", "AdamW is robust; SGD with momentum is the classic AlphaZero choice.",
                          choices=["adamw", "sgd"]),
    "train.min_lr": _f("Final learning rate", "Learning rate at the end of the cosine schedule.",
                       min=0.0, max=1.0, step="any"),
    "train.lr_schedule": _f("LR schedule", "cosine decays from the peak to the final learning rate over "
                            "all iterations; constant keeps the peak.", choices=["cosine", "constant"]),
    "train.warmup_steps": _f("Warm-up steps", "Steps over which the learning rate rises at the start.", min=0),
    "train.momentum": _f("Momentum", "Momentum of SGD (ignored by AdamW).", min=0.0, max=1.0, step=0.01),
    "train.weight_decay": _f("Weight decay", "L2 regularisation of the weights.", min=0.0, max=1.0, step="any"),
    "train.grad_clip": _f("Gradient clip", "Maximum gradient norm (0 = off).", min=0.0, step="any"),
    "train.value_loss_weight": _f("Value loss weight", "Weight of the value loss relative to the policy loss.",
                                  min=0.0, max=10.0, step=0.1),
    "train.replay_capacity": _f("Replay buffer", "Samples kept for training. Larger remembers older games, "
                                "smaller adapts faster.", min=1, step=1000),
    "train.replay_window_iterations": _f("Replay window", "If > 0: train only on samples of the last N "
                                         "iterations.", min=0),
    "train.min_replay_size": _f("Minimum buffer", "Training starts once the buffer holds this many samples.",
                                min=1),
    "train.sample_reuse": _f("Sample reuse", "How often each new sample is trained on (on average); sets "
                             "the number of training steps per iteration.", min=0.1, max=100.0, step=0.5),
    "train.steps_per_iteration": _f("Steps per iteration", "If > 0: a fixed number of training steps per "
                                    "iteration instead of sample reuse.", min=0),
    "train.augment": _f("Augmentation", "Train on symmetric copies of the positions as well: rotated by 180 degrees (Hex), "
                        "all rotations and reflections (Reversi); games without symmetry ignore it.",
                        type="bool"),
    "train.checkpoint_keep": _f("Checkpoints kept", "Rolling iteration checkpoints that are kept.", min=1),
    "train.checkpoint_milestone_every": _f("Milestone every", "Every N-th iteration checkpoint is kept "
                                           "forever (0 = off).", min=0),
    "eval.games": _f("Evaluation games", "Games per evaluation match (even numbers give both colours the "
                     "same number of games).", min=2, max=10000),
    "eval.simulations": _f("Evaluation simulations", "Search budget of the network in evaluation games.",
                           min=1, max=20000),
    "eval.opening_moves": _f("Opening moves", "Random opening moves for variety; each opening is played "
                             "with both colours.", min=0, max=20),
    "eval.gating": _f("Gating", "AlphaGo-Zero style: self-play only uses a network that beat the previous "
                      "best.", type="bool"),
    "eval.gating_threshold": _f("Gating threshold", "Score a new network needs to be accepted as best.",
                                min=0.0, max=1.0, step=0.01),
    "eval.baseline": _f("Baseline", "Fixed opponent that measures absolute progress.",
                        choices=["rollout", "none"]),
    "eval.baseline_simulations": _f("Baseline simulations", "Search budget of the random-rollout MCTS "
                                    "baseline.", min=1, max=100000),
}
SECTIONS = {"": "General", "game": "Game", "model": "Network", "mcts": "Search (MCTS)",
            "selfplay": "Self-play", "train": "Training", "eval": "Evaluation"}


def flatten(values: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in values.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def unflatten(flat: dict[str, Any]) -> dict:
    out: dict = {}
    for key, value in flat.items():
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return out


def schema() -> list[dict]:
    """Field descriptions for the editor, in display order, with type and default."""
    defaults = flatten(Config().to_dict())
    out = []
    for key, info in SCHEMA.items():
        if info["level"] == "derived":  # follows from other values, not edited
            continue
        default = defaults[key]
        kind = info.get("type") or ("choice" if "choices" in info else
                                    "bool" if isinstance(default, bool) else
                                    "int" if isinstance(default, int) else
                                    "float" if isinstance(default, float) else "str")
        section = key.rsplit(".", 1)[0] if "." in key else ""
        out.append({"key": key, "section": section, "section_label": SECTIONS[section], "type": kind,
                    "default": default, **info})
    order = list(SECTIONS)
    out.sort(key=lambda f: (order.index(f["section"]), f["level"] != "basic"))
    return out


# ----------------------------------------------------------------------------- TOML writer
def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise TemplateError("values must be finite numbers")
        text = repr(v)
        return text if any(c in text for c in ".en") else text + ".0"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)  # JSON string escapes are valid TOML basic strings
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TemplateError(f"cannot store a value of type {type(v).__name__} in a template")


def _toml_key(k: str) -> str:
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else json.dumps(k)


def dumps_toml(data: dict, header: str = "") -> str:
    lines = [f"# {line}" if line else "#" for line in header.splitlines()]

    def table(node: dict, path: str) -> None:
        scalars = {k: v for k, v in node.items() if not isinstance(v, dict)}
        if path and scalars:
            lines.append("")
            lines.append(f"[{path}]")
        for k, v in scalars.items():
            lines.append(f"{_toml_key(k)} = {_toml_value(v)}")
        for k, v in node.items():
            if isinstance(v, dict):
                table(v, f"{path}.{_toml_key(k)}" if path else _toml_key(k))

    table(data, "")
    return "\n".join(lines).lstrip("\n") + "\n"


# ----------------------------------------------------------------------------- store
class TemplateStore:
    """CRUD for the template files of a project."""

    def __init__(self, root: Path, base_dir: Path = BASE_TEMPLATES_DIR):
        self.root = Path(root).resolve()
        self.base_dir = base_dir                 # base templates ship inside the package
        self.dir = self.root / TEMPLATES_DIR     # the user's templates
        self.legacy_dir = self.root / LEGACY_DIR

    # ------------------------------------------------------------- reading
    def _paths(self) -> dict[str, Path]:
        found: dict[str, Path] = {name: self.base_dir / f"{name}.toml" for name in BASE_TEMPLATES
                                  if (self.base_dir / f"{name}.toml").is_file()}
        for folder in (self.dir, self.legacy_dir):  # base templates win, then templates/, then configs/
            if folder.is_dir():
                for p in sorted(folder.glob("*.toml")):
                    if not p.name.startswith("."):
                        found.setdefault(p.stem, p)
        return found

    def _display_path(self, p: Path) -> str:
        try:
            return p.relative_to(self.root).as_posix()
        except ValueError:
            return f"built-in: {p.name}"

    def path(self, name: str) -> Path:
        p = self._paths().get(name)
        if p is None:
            raise TemplateError(f"template {name!r} not found", 404)
        return p

    @staticmethod
    def is_base(name: str) -> bool:
        return name in BASE_TEMPLATES

    def read(self, name: str) -> dict:
        p = self.path(name)
        info = {"name": name, "path": self._display_path(p), "base": p.parent == self.base_dir,
                "legacy": p.parent == self.legacy_dir, "modified": p.stat().st_mtime}
        info["read_only"] = info["base"] or info["legacy"]
        try:
            text = p.read_text(encoding="utf-8")
            data = tomllib.loads(text)
            cfg = config_from_dict(data)
            validate(cfg)
        except Exception as exc:  # broken files are listed with their error instead of breaking the page
            return {**info, "error": f"{type(exc).__name__}: {exc}"}
        meta = data.get(META_SECTION, {}) if isinstance(data.get(META_SECTION), dict) else {}
        header = [ln[1:].strip() for ln in text.splitlines()[:3] if ln.startswith("#")]
        return {**info, "values": cfg.to_dict(), "text": text, "game": cfg.game.name,
                "description": meta.get("description") or " ".join(header),
                "adaptive": bool(meta.get("adaptive", False)) and not info["read_only"],
                "wizard": meta.get("wizard"), "copied_from": meta.get("copied_from"),
                "created": meta.get("created")}

    def list(self) -> list[dict]:
        items = [self.read(n) for n in self._paths()]
        items.sort(key=lambda t: (not t["base"], BASE_TEMPLATES.index(t["name"]) if t["base"] else 0,
                                  t["name"].lower()))
        return items

    # ------------------------------------------------------------- writing
    def _check_name(self, name: str) -> None:
        if not NAME_RE.match(name or ""):
            raise TemplateError("template names use letters, digits, '-' and '_' (at most 40 characters) "
                                "and start with a letter or digit")

    def _check_writable(self, name: str) -> Path:
        p = self.path(name)
        if p.parent == self.base_dir:
            raise TemplateError(f"{name!r} is a base template and cannot be changed; copy it instead", 403)
        if p.parent == self.legacy_dir:
            raise TemplateError(f"{name!r} is in the old '{LEGACY_DIR}' folder; copy it to edit it", 403)
        return p

    def _write(self, name: str, values: dict, meta: dict) -> dict:
        try:
            cfg = config_from_dict(values)
            validate(cfg)
        except Exception as exc:
            raise TemplateError(f"invalid template: {exc}") from exc
        data = cfg.to_dict()
        data[META_SECTION] = {k: v for k, v in meta.items() if v is not None}
        header = (f"Template '{name}' - created with the HexAlphaZero GUI.\n"
                  "Values are documented in hexzero/templates.py (SCHEMA) and in the GUI editor.")
        text = dumps_toml(data, header)
        tomllib.loads(text)  # never write a file that cannot be read back
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"{name}.toml"
        tmp = path.with_name(f".{name}.{os.getpid()}.tmp")
        tmp.write_text(text, encoding="utf-8")
        replace_file(tmp, path)
        return self.read(name)

    def _meta(self, name: str) -> dict:
        try:
            data = tomllib.loads(self.path(name).read_text(encoding="utf-8"))
        except (TemplateError, OSError, tomllib.TOMLDecodeError):
            return {}
        meta = data.get(META_SECTION)
        return dict(meta) if isinstance(meta, dict) else {}

    def create(self, name: str, values: dict, description: str = "", adaptive: bool = True,
               wizard: dict | None = None, copied_from: str | None = None) -> dict:
        self._check_name(name)
        if name in self._paths():
            raise TemplateError(f"a template named {name!r} already exists", 409)
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        return self._write(name, values, {"description": description.strip(), "adaptive": adaptive,
                                          "created": now, "copied_from": copied_from,
                                          "wizard": wizard or None})

    def update(self, name: str, values: dict | None = None, description: str | None = None,
               adaptive: bool | None = None, text: str | None = None) -> dict:
        p = self._check_writable(name)
        meta = self._meta(name)
        if text is not None:  # raw TOML from the text editor: validated, then stored as written
            try:
                data = tomllib.loads(text)
                validate(config_from_dict(data))
            except Exception as exc:
                raise TemplateError(f"invalid template: {exc}") from exc
            tmp = p.with_name(f".{name}.{os.getpid()}.tmp")
            tmp.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
            replace_file(tmp, p)
            return self.read(name)
        if values is None:
            values = config_from_dict(tomllib.loads(p.read_text(encoding="utf-8"))).to_dict()
        if description is not None:
            meta["description"] = description.strip()
        if adaptive is not None:
            meta["adaptive"] = bool(adaptive)
        meta["modified"] = time.strftime("%Y-%m-%d %H:%M:%S")
        return self._write(name, values, meta)

    def copy(self, source: str, new_name: str) -> dict:
        src = self.read(source)
        if "error" in src:
            raise TemplateError(f"template {source!r} cannot be read: {src['error']}")
        values = dict(src["values"])
        values["run_name"] = new_name
        return self.create(new_name, values, src.get("description", ""), adaptive=True,
                           wizard=src.get("wizard"), copied_from=source)

    def delete(self, name: str, in_use_by: list[str] | None = None) -> None:
        p = self.path(name)
        if self.is_base(name):
            raise TemplateError(f"{name!r} is a base template and cannot be deleted", 403)
        if in_use_by:
            raise TemplateError(f"{name!r} is in use by the running training run(s) {', '.join(in_use_by)}; "
                                "stop them first", 409)
        p.unlink()

    def set_values(self, name: str, changes: dict[str, Any]) -> dict:
        """Change single values (``"section.key": value``), e.g. when the learning engine adapts a template."""
        tpl = self.read(name)
        if "error" in tpl:
            raise TemplateError(tpl["error"])
        flat = flatten(tpl["values"])
        unknown = [k for k in changes if k not in flat]
        if unknown:
            raise TemplateError(f"unknown keys {unknown}")
        flat.update(changes)
        return self.update(name, unflatten(flat))

