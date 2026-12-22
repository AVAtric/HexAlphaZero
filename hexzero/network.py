"""Policy/value network: a fully convolutional residual tower with squeeze-excitation.

The network is board-size agnostic: the policy head is a 1x1 convolution producing
``policy_planes`` logits per square (Hex: one, the cell to play; Checkers: eight, a step or a
capture in each direction), and the value head uses global pooling. The input is the game's compact
canonical planes (:mod:`hexzero.games`) plus a constant plane of ones that lets the zero-padded
convolutions locate the edges. For Hex:

0. stones of the player to move (who connects left-right),
1. stones of the opponent,
2. ones.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

INPUT_PLANES = 3  # Hex (kept for older code; the shape comes from ModelConfig)


class SqueezeExcitation(nn.Module):
    """Global pooling -> per-channel scale and bias (as in Leela Zero / KataGo)."""

    def __init__(self, channels: int, ratio: int):
        super().__init__()
        hidden = max(channels // ratio, 8)
        self.fc1 = nn.Linear(2 * channels, hidden)
        self.fc2 = nn.Linear(hidden, 2 * channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat((x.mean(dim=(2, 3)), x.amax(dim=(2, 3))), dim=1)
        gamma, beta = self.fc2(F.relu(self.fc1(pooled))).chunk(2, dim=1)
        return x * torch.sigmoid(gamma)[:, :, None, None] + beta[:, :, None, None]


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, se_ratio: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SqueezeExcitation(channels, se_ratio) if se_ratio > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(out + x)


class PolicyValueNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        c = cfg.channels
        self.stem = nn.Sequential(
            nn.Conv2d(cfg.input_planes, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[ResidualBlock(c, cfg.se_ratio) for _ in range(cfg.blocks)])
        self.policy_head = nn.Sequential(
            nn.Conv2d(c, cfg.policy_channels, 1, bias=False),
            nn.BatchNorm2d(cfg.policy_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(cfg.policy_channels, cfg.policy_planes, 1),
        )
        self.value_conv = nn.Sequential(
            nn.Conv2d(c, cfg.value_channels, 1, bias=False),
            nn.BatchNorm2d(cfg.value_channels),
            nn.ReLU(inplace=True),
        )
        self.value_fc = nn.Sequential(
            nn.Linear(2 * cfg.value_channels, cfg.value_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.value_hidden, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Zero-init the last BN of each residual block: the tower starts as identity.
        for block in self.tower:
            nn.init.zeros_(block.bn2.weight)
        # Start with a near-uniform policy and a neutral value.
        nn.init.zeros_(self.policy_head[-1].weight)
        nn.init.zeros_(self.policy_head[-1].bias)
        nn.init.zeros_(self.value_fc[-1].weight)
        nn.init.zeros_(self.value_fc[-1].bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x``: ``(B, input_planes, n, n)`` -> policy logits ``(B, policy_planes*n*n)`` (plane-major),
        value ``(B,)`` in ``[-1, 1]``."""
        h = self.tower(self.stem(x))
        policy = self.policy_head(h).flatten(1)
        v = self.value_conv(h)
        v = torch.cat((v.mean(dim=(2, 3)), v.amax(dim=(2, 3))), dim=1)
        value = torch.tanh(self.value_fc(v)).squeeze(1)
        return policy, value


HexNet = PolicyValueNet  # the name used before Checkers was added


def build_input(planes: torch.Tensor) -> torch.Tensor:
    """Compact ``(B, P, n, n)`` int8 planes -> float network input ``(B, P + 1, n, n)``."""
    planes = planes.float()
    ones = torch.ones_like(planes[:, :1])
    return torch.cat((planes, ones), dim=1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
