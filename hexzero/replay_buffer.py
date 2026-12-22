"""Ring-buffer replay memory with symmetry augmentation and on-disk persistence."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .fileio import replace_file


def _dihedral(planes: np.ndarray, policy: np.ndarray, n: int, rng: np.random.Generator):
    """Each sample in one of the eight symmetries of the square (4 rotations, each optionally
    mirrored), drawn uniformly; the policy (one value per square) is transformed with its planes."""
    pol = policy.reshape(len(policy), n, n)
    k = rng.integers(0, 8, size=len(policy))
    out_planes, out_pol = planes.copy(), pol.copy()
    for t in range(1, 8):
        sel = k == t
        if not sel.any():
            continue
        p, q = planes[sel], pol[sel]
        if t >= 4:  # mirror left-right
            p, q = p[..., ::-1], q[..., ::-1]
        out_planes[sel] = np.rot90(p, t % 4, axes=(2, 3))
        out_pol[sel] = np.rot90(q, t % 4, axes=(1, 2))
    return out_planes, out_pol.reshape(len(policy), n * n)


class ReplayBuffer:
    """Stores canonical training samples.

    * ``planes``: ``(P, n, n)`` int8 compact canonical planes of the game (Hex: own / opponent stones)
    * ``policy``: ``(A,)`` float32 MCTS visit distribution over the canonical actions
    * ``value``:  float32 target from the perspective of the player to move
    * ``iteration``: int32 self-play iteration that produced the sample
    """

    def __init__(self, capacity: int, board_size: int, planes: int = 2, actions: int | None = None,
                 symmetry: str = "rot180"):
        self.capacity = capacity
        self.board_size = board_size
        self.symmetry = symmetry
        n = board_size
        self.planes = np.zeros((capacity, planes, n, n), dtype=np.int8)
        self.policy = np.zeros((capacity, actions or n * n), dtype=np.float32)
        self.value = np.zeros(capacity, dtype=np.float32)
        self.iteration = np.full(capacity, -1, dtype=np.int32)
        self.size = 0
        self.pos = 0
        self.total_added = 0

    def __len__(self) -> int:
        return self.size

    def add(self, planes: np.ndarray, policy: np.ndarray, value: np.ndarray, iteration: int) -> None:
        count = len(value)
        if count == 0:
            return
        self.total_added += count
        if count > self.capacity:  # keep only the newest samples
            planes, policy, value = planes[-self.capacity:], policy[-self.capacity:], value[-self.capacity:]
            count = self.capacity
        idx = (self.pos + np.arange(count)) % self.capacity
        self.planes[idx] = planes
        self.policy[idx] = policy
        self.value[idx] = value
        self.iteration[idx] = iteration
        self.pos = int((self.pos + count) % self.capacity)
        self.size = min(self.size + count, self.capacity)

    def valid_indices(self, min_iteration: int | None = None) -> np.ndarray:
        idx = np.arange(self.size)
        if min_iteration is not None:
            idx = idx[self.iteration[: self.size] >= min_iteration]
        return idx

    def sample(self, batch_size: int, rng: np.random.Generator, augment: bool = True,
               indices: np.ndarray | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pool = indices if indices is not None and len(indices) else np.arange(self.size)
        pick = pool[rng.integers(0, len(pool), size=batch_size)]
        planes = self.planes[pick]
        policy = self.policy[pick]
        value = self.value[pick]
        if augment and self.symmetry == "dihedral" and policy.shape[1] == self.board_size ** 2:
            planes, policy = _dihedral(planes, policy, self.board_size, rng)
        elif augment and self.symmetry == "rot180":
            # 180-degree rotation keeps every edge assignment; it reverses the flat index order.
            flip = rng.random(batch_size) < 0.5
            if flip.any():
                planes = planes.copy()
                policy = policy.copy()
                planes[flip] = planes[flip][:, :, ::-1, ::-1]
                policy[flip] = policy[flip][:, ::-1]
        return (torch.from_numpy(np.ascontiguousarray(planes)),
                torch.from_numpy(np.ascontiguousarray(policy)),
                torch.from_numpy(value.copy()))

    # ------------------------------------------------------------ persistence
    def snapshot(self) -> dict[str, np.ndarray]:
        """A copy of the contents, oldest sample first (what :meth:`write` stores)."""
        order = (np.arange(self.size) + (self.pos if self.size == self.capacity else 0)) % self.capacity
        return {"planes": self.planes[order], "policy": self.policy[order], "value": self.value[order],
                "iteration": self.iteration[order], "total_added": np.int64(self.total_added),
                "board_size": np.int64(self.board_size)}

    @staticmethod
    def write(path: str | Path, snapshot: dict[str, np.ndarray]) -> None:
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, **snapshot)
        replace_file(tmp, path)

    def save(self, path: str | Path) -> None:
        self.write(path, self.snapshot())

    def load(self, path: str | Path) -> None:
        with np.load(path) as data:
            if int(data["board_size"]) != self.board_size:
                raise ValueError("replay buffer board size mismatch")
            if data["planes"].shape[1:] != self.planes.shape[1:] or data["policy"].shape[1:] != self.policy.shape[1:]:
                raise ValueError("the replay buffer belongs to another game")
            self.size = self.pos = 0
            count = len(data["value"])
            keep = slice(max(0, count - self.capacity), count)
            iters = data["iteration"][keep]
            planes, policy, value = data["planes"][keep], data["policy"][keep], data["value"][keep]
            n = len(value)
            self.planes[:n], self.policy[:n], self.value[:n], self.iteration[:n] = planes, policy, value, iters
            self.size = n
            self.pos = n % self.capacity
            self.total_added = int(data["total_added"])
