"""AlphaZero-style PUCT Monte-Carlo tree search.

Features
--------
* PUCT selection with the AlphaZero ``c_puct(N)`` schedule.
* First-play urgency (FPU) reduction for unvisited children.
* Dirichlet noise at the root (re-applied to the clean priors on every search).
* Batched leaf evaluation with virtual loss; :func:`batched_search` drives
  *many* trees at once so that one network call serves several games.
* Tree reuse between moves.

Value convention: edge statistics ``W[a] / N[a]`` are from the perspective of
the player who makes move ``a`` (the player to move at the parent node). Players
need not alternate (a Checkers multi-jump is several moves of the same player):
backups compare each node's player with the leaf's.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .config import MCTSConfig
from .evaluator import Evaluator


class Node:
    __slots__ = ("to_play", "actions", "priors", "raw_priors", "N", "W", "children",
                 "visits", "value", "expanded", "pending", "terminal", "outcome")

    def __init__(self, to_play: int, terminal: bool = False, outcome: float = -1.0):
        self.to_play = to_play
        self.terminal = terminal      # the game is over here
        self.outcome = outcome        # its result for ``to_play`` (-1 lost, 0 drawn)
        self.expanded = False
        self.pending = False          # waiting for a network evaluation
        self.visits = 0.0             # sum of N (including in-flight virtual visits)
        self.value = 0.0              # network value (player-to-move perspective)
        self.actions: np.ndarray | None = None
        self.priors: np.ndarray | None = None
        self.raw_priors: np.ndarray | None = None
        self.N: np.ndarray | None = None
        self.W: np.ndarray | None = None
        self.children: list[Node | None] | None = None

    def expand(self, legal: np.ndarray, priors_full: np.ndarray, value: float) -> None:
        p = priors_full[legal].astype(np.float64)
        total = p.sum()
        p = p / total if total > 1e-12 else np.full(len(legal), 1.0 / len(legal))
        self.actions = legal
        self.priors = p
        self.raw_priors = p
        self.N = np.zeros(len(legal))
        self.W = np.zeros(len(legal))
        self.children = [None] * len(legal)
        self.value = float(value)
        self.expanded = True
        self.pending = False

    def q(self) -> float:
        """Mean search value of this node from its player-to-move perspective
        (edge statistics are already from that player's point of view)."""
        n = self.N.sum() if self.expanded else 0.0
        return float(self.W.sum() / n) if n > 0 else self.value


class _Leaf:
    __slots__ = ("tree", "node", "state", "path")

    def __init__(self, tree: "MCTS", node: Node, state, path: list):
        self.tree, self.node, self.state, self.path = tree, node, state, path


class MCTS:
    """Search tree for one game. Use :func:`batched_search` (or :meth:`search`)."""

    def __init__(self, cfg: MCTSConfig, rng: np.random.Generator | None = None):
        self.cfg = cfg
        self.rng = rng or np.random.default_rng()
        self.root_state = None
        self.root: Node | None = None

    @staticmethod
    def _node(state) -> Node:
        if state.is_terminal():
            return Node(state.to_play, True, state.terminal_value())
        return Node(state.to_play)

    # ------------------------------------------------------------ tree reuse
    def set_root(self, state) -> None:
        self.root_state = state.copy()
        self.root = self._node(state)

    def advance(self, action: int) -> None:
        """Move the root to the child reached by ``action`` (keeps its subtree if available)."""
        assert self.root_state is not None
        self.root_state.play(action)
        child = None
        if self.cfg.reuse_tree and self.root is not None and self.root.expanded:
            idx = np.flatnonzero(self.root.actions == action)
            if len(idx):
                child = self.root.children[int(idx[0])]
        if child is None or child.pending:
            child = self._node(self.root_state)
        self.root = child

    # ------------------------------------------------------------ selection
    def _c_puct(self, visits: float) -> float:
        cfg = self.cfg
        return math.log((1.0 + visits + cfg.c_puct_base) / cfg.c_puct_base) + cfg.c_puct_init

    def _select(self, node: Node, is_root: bool) -> int:
        N, W = node.N, node.W
        visited = N > 0
        fpu_red = self.cfg.root_fpu_reduction if is_root else self.cfg.fpu_reduction
        fpu = node.value - fpu_red * math.sqrt(float(node.priors[visited].sum()))
        q = np.where(visited, W / np.maximum(N, 1e-9), fpu)
        parent_visits = node.visits + 1.0  # the node's own visit plus its children's
        u = self._c_puct(parent_visits) * math.sqrt(parent_visits) * node.priors / (1.0 + N)
        score = q + u
        return int(np.argmax(score))

    def _collect(self) -> _Leaf | str:
        """Run one selection pass. Returns a leaf to evaluate, ``"done"`` if the
        simulation was completed (terminal leaf), or ``"collision"``."""
        vl = self.cfg.virtual_loss
        node = self.root
        state = self.root_state.copy()
        path: list[tuple[Node, int]] = []
        while True:
            if node.terminal:
                self._backup(path, node.outcome, node.to_play)
                return "done"
            if not node.expanded:
                if node.pending:
                    self._revert(path)
                    return "collision"
                node.pending = True
                return _Leaf(self, node, state, path)
            idx = self._select(node, node is self.root)
            node.N[idx] += vl
            node.W[idx] -= vl
            node.visits += vl
            path.append((node, idx))
            state.play(int(node.actions[idx]))
            child = node.children[idx]
            if child is None:
                child = self._node(state)
                node.children[idx] = child
            node = child

    def _revert(self, path: list[tuple[Node, int]]) -> None:
        vl = self.cfg.virtual_loss
        for node, idx in path:
            node.N[idx] -= vl
            node.W[idx] += vl
            node.visits -= vl

    def _backup(self, path: list[tuple[Node, int]], leaf_value: float, leaf_player: int) -> None:
        """``leaf_value`` is from the perspective of ``leaf_player``, the player to move at the leaf."""
        vl = self.cfg.virtual_loss
        for node, idx in path:
            v = leaf_value if node.to_play == leaf_player else -leaf_value
            node.N[idx] += 1.0 - vl
            node.W[idx] += v + vl
            node.visits += 1.0 - vl

    def add_root_noise(self) -> None:
        root = self.root
        if not root.expanded or len(root.actions) < 2 or self.cfg.dirichlet_epsilon <= 0:
            return
        noise = self.rng.dirichlet([self.cfg.dirichlet_alpha] * len(root.actions))
        eps = self.cfg.dirichlet_epsilon
        root.priors = (1.0 - eps) * root.raw_priors + eps * noise

    def clear_root_noise(self) -> None:
        if self.root is not None and self.root.expanded:
            self.root.priors = self.root.raw_priors

    # ------------------------------------------------------------ results
    def visit_policy(self) -> np.ndarray:
        """Root visit distribution over real board cells."""
        pi = np.zeros(self.root_state.num_actions, dtype=np.float32)
        root = self.root
        if root.expanded and root.N.sum() > 0:
            pi[root.actions] = root.N / root.N.sum()
        return pi

    def root_value(self) -> float:
        return self.root.q()

    def select_action(self, temperature: float) -> int:
        root = self.root
        counts = root.N
        if temperature <= 1e-3:
            best = np.flatnonzero(counts == counts.max())
            return int(root.actions[self.rng.choice(best)])
        logits = np.log(np.maximum(counts, 1e-12)) / temperature
        p = np.exp(logits - logits.max())
        p *= counts > 0
        p /= p.sum()
        return int(root.actions[self.rng.choice(len(p), p=p)])

    def search(self, evaluator: Evaluator, num_simulations: int, add_noise: bool = False) -> None:
        batched_search([self], evaluator, [num_simulations], [add_noise])

    def principal_variation(self, max_len: int = 10) -> list[int]:
        pv, node = [], self.root
        while node is not None and node.expanded and node.N.sum() > 0 and len(pv) < max_len:
            idx = int(np.argmax(node.N))
            pv.append(int(node.actions[idx]))
            node = node.children[idx]
        return pv


def batched_search(trees: Sequence[MCTS], evaluator: Evaluator, simulations: Sequence[int],
                   add_noise: Sequence[bool]) -> int:
    """Search all ``trees`` until each root has received ``simulations[i]`` visits
    (visits inherited through tree reuse count). Leaves of all trees are evaluated
    together in batches. Returns the number of network evaluations requested."""
    evaluations = 0
    # 1) make sure all roots are expanded so that root noise can be applied
    unexpanded = [t for t in trees if not t.root.expanded and not t.root.terminal]
    if unexpanded:
        priors, values = evaluator.evaluate([t.root_state for t in unexpanded])
        evaluations += len(unexpanded)
        for t, p, v in zip(unexpanded, priors, values):
            t.root.expand(np.asarray(t.root_state.legal_actions(), dtype=np.int64), p, v)
    for t, noise in zip(trees, add_noise):
        if noise:
            t.add_root_noise()
        else:
            t.clear_root_noise()

    active = [(t, n) for t, n in zip(trees, simulations) if not t.root.terminal]
    while active:
        leaves: list[_Leaf] = []
        still_active = []
        for tree, target in active:
            remaining = target - int(round(tree.root.visits))
            if remaining <= 0:
                continue
            still_active.append((tree, target))
            for _ in range(min(tree.cfg.leaf_batch_size, remaining)):
                result = tree._collect()
                if result == "collision":
                    break
                if result != "done":
                    leaves.append(result)
        active = still_active
        if leaves:
            priors, values = evaluator.evaluate([leaf.state for leaf in leaves])
            evaluations += len(leaves)
            for leaf, p, v in zip(leaves, priors, values):
                leaf.node.expand(np.asarray(leaf.state.legal_actions(), dtype=np.int64), p, float(v))
                leaf.tree._backup(leaf.path, float(v), leaf.node.to_play)
    return evaluations
