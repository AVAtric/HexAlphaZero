"""Shared helpers: devices, seeding, logging, checkpoints."""
from __future__ import annotations

import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import Config, ModelConfig, config_from_dict
from .network import HexNet
from .fileio import replace_file

log = logging.getLogger("hexzero")


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_logging(log_file: Path | None = None, level: int = logging.INFO) -> None:
    root = logging.getLogger("hexzero")
    root.setLevel(level)
    for handler in list(root.handlers):  # closed, so no log file stays open (Windows cannot delete it)
        root.removeHandler(handler)
        if isinstance(handler, logging.FileHandler):
            handler.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    root.propagate = False


def close_file_logging() -> None:
    """Close the log files of :func:`setup_logging`; console logging continues."""
    root = logging.getLogger("hexzero")
    for handler in list(root.handlers):
        if isinstance(handler, logging.FileHandler):
            root.removeHandler(handler)
            handler.close()


class MetricsWriter:
    """Appends one JSON object per iteration to ``metrics.jsonl``; mirrors to TensorBoard if available."""

    def __init__(self, run_dir: Path, tensorboard: bool):
        self.path = run_dir / "metrics.jsonl"
        self.tb = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb = SummaryWriter(str(run_dir / "tensorboard"))
            except Exception:  # tensorboard is optional
                self.tb = None

    def write(self, iteration: int, metrics: dict[str, Any]) -> None:
        record = {"iteration": iteration, "time": time.time(), **metrics}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        if self.tb is not None:
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    self.tb.add_scalar(k, v, iteration)
            self.tb.flush()

    def close(self) -> None:
        if self.tb is not None:
            self.tb.close()


def save_checkpoint(path: Path, model: HexNet, cfg: Config, iteration: int, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "model_config": vars(model.cfg),
        "config": cfg.to_dict(),
        "iteration": iteration,
        **(extra or {}),
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    replace_file(tmp, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> dict:
    """Load a checkpoint safely: ``weights_only=True`` restores tensors and plain data only and
    never runs code from the file, so checkpoints from others cannot execute anything."""
    return torch.load(path, map_location=device, weights_only=True)


def model_from_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[HexNet, Config, dict]:
    ckpt = load_checkpoint(path, device)
    model = HexNet(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    cfg = config_from_dict(ckpt["config"])
    return model, cfg, ckpt


def size_text(n: float | None) -> str:
    """Bytes as text: 512 KB, 3.4 MB, 1.2 GB."""
    if n is None:
        return "-"
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("bytes", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return "-"
