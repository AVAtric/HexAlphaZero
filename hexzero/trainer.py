"""Network optimisation: loss, optimiser, learning-rate schedule."""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .config import TrainConfig
from .network import HexNet, build_input
from .replay_buffer import ReplayBuffer


@dataclass
class LossTerms:
    total: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor
    policy_entropy: torch.Tensor
    target_entropy: torch.Tensor


def illegal_moves(game: str, planes: torch.Tensor) -> torch.Tensor | None:
    """Actions that cannot be legal in the (canonical) positions ``planes``; they are left out of the
    policy. Hex: occupied cells. Checkers: squares without an own piece, and backward moves of men
    (the exact legal moves depend on captures elsewhere; the targets put no weight on the others)."""
    if game == "hex":
        return (planes[:, 0] + planes[:, 1]).flatten(1) > 0
    if game == "checkers":
        men, kings = planes[:, 0].flatten(1) > 0, planes[:, 1].flatten(1) > 0
        forward, backward = ~(men | kings), ~kings
        # kinds: step / jump x directions up-left, up-right, down-left, down-right (canonical: up)
        return torch.cat([forward, forward, backward, backward] * 2, dim=1)
    return None


def compute_loss(model: HexNet, planes: torch.Tensor, target_pi: torch.Tensor, target_v: torch.Tensor,
                 value_weight: float = 1.0, game: str = "hex") -> LossTerms:
    """Soft-target cross-entropy for the policy (impossible moves masked) + MSE for the value."""
    x = build_input(planes)
    logits, value = model(x)
    logits = logits.float()
    illegal = illegal_moves(game, planes)
    if illegal is not None:
        logits = logits.masked_fill(illegal, -1e9)
    log_p = F.log_softmax(logits, dim=1)
    policy_loss = -(target_pi * log_p).sum(dim=1).mean()
    value_loss = F.mse_loss(value.float(), target_v)
    with torch.no_grad():
        p = log_p.exp()
        policy_entropy = -(p * log_p).sum(dim=1).mean()
        target_entropy = -(target_pi * torch.log(target_pi.clamp_min(1e-12))).sum(dim=1).mean()
    return LossTerms(policy_loss + value_weight * value_loss, policy_loss, value_loss, policy_entropy,
                     target_entropy)


class NonFiniteLoss(RuntimeError):
    """The loss became NaN or infinite: the weights diverged (usually a too high learning rate)."""


class Trainer:
    def __init__(self, model: HexNet, cfg: TrainConfig, device: torch.device, total_steps_hint: int,
                 game: str = "hex"):
        self.model = model
        self.game = game
        self.cfg = cfg
        self.device = device
        self.step = 0
        self.total_steps_hint = max(1, total_steps_hint)
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            (no_decay if p.ndim <= 1 or name.endswith(".bias") else decay).append(p)
        groups = [{"params": decay, "weight_decay": cfg.weight_decay},
                  {"params": no_decay, "weight_decay": 0.0}]
        if cfg.optimizer == "sgd":
            self.optimizer = torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum, nesterov=True)
        else:
            self.optimizer = torch.optim.AdamW(groups, lr=cfg.lr)
        self.amp_dtype = torch.bfloat16 if device.type == "cuda" else None

    def lr_at(self, step: int) -> float:
        cfg = self.cfg
        if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
            return cfg.lr * (step + 1) / cfg.warmup_steps
        if cfg.lr_schedule == "constant":
            return cfg.lr
        progress = min(1.0, (step - cfg.warmup_steps) / max(1, self.total_steps_hint - cfg.warmup_steps))
        return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * progress))

    def train(self, buffer: ReplayBuffer, steps: int, rng: np.random.Generator,
              indices: np.ndarray | None = None) -> dict[str, float]:
        self.model.train()
        sums: dict[str, float] = {}
        skipped = 0
        for _ in range(steps):
            lr = self.lr_at(self.step)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            planes, pi, v = buffer.sample(self.cfg.batch_size, rng, self.cfg.augment, indices)
            # convert on the CPU: int8 tensors are not supported by every accelerator backend (e.g. MPS)
            planes, pi, v = planes.float().to(self.device), pi.to(self.device), v.to(self.device)
            amp = (torch.autocast(self.device.type, dtype=self.amp_dtype) if self.amp_dtype is not None
                   else contextlib.nullcontext())
            with amp:
                terms = compute_loss(self.model, planes, pi, v, self.cfg.value_loss_weight, self.game)
            self.optimizer.zero_grad(set_to_none=True)
            terms.total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                       self.cfg.grad_clip if self.cfg.grad_clip > 0 else float("inf"))
            # one transfer from the device per step (each .item() would wait for the GPU separately)
            loss, policy, value, target_entropy, entropy, norm = torch.stack(
                [terms.total.detach().float(), terms.policy.detach().float(), terms.value.detach().float(),
                 terms.target_entropy.float(), terms.policy_entropy.float(), grad_norm.float()]).tolist()
            if not math.isfinite(loss):
                self.optimizer.zero_grad(set_to_none=True)
                self.model.eval()
                raise NonFiniteLoss(f"loss is {loss} at step {self.step} (lr {lr:.2e})")
            if not math.isfinite(norm):  # one bad batch must not corrupt the weights
                skipped += 1
                self.optimizer.zero_grad(set_to_none=True)
                if skipped > max(3, steps // 4):
                    self.model.eval()
                    raise NonFiniteLoss(f"{skipped} steps with invalid gradients (lr {lr:.2e})")
                continue
            self.optimizer.step()
            self.step += 1
            stats = {
                "loss": loss,
                "policy_loss": policy,
                "value_loss": value,
                "policy_kl": policy - target_entropy,
                "policy_entropy": entropy,
                "grad_norm": norm,
                "lr": lr,
            }
            for k, val in stats.items():
                sums[k] = sums.get(k, 0.0) + val
        self.model.eval()
        done = max(1, steps - skipped)
        out = {k: val / done for k, val in sums.items()}
        if skipped:
            out["skipped_steps"] = float(skipped)
        return out

    def state_dict(self) -> dict:
        return {"optimizer": self.optimizer.state_dict(), "step": self.step,
                "total_steps_hint": self.total_steps_hint}

    def load_state_dict(self, state: dict) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = int(state["step"])
        # total_steps_hint is deliberately *not* restored: it follows the current config, so a run
        # resumed with more iterations gets a correspondingly longer learning-rate schedule.
