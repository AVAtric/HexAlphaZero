"""Helpers shared by the pages: choosing a network or another player."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable

from ...games import DEFAULT_GAME, game_of_item
from ...services import RANDOM, ROLLOUT

ROLLOUT_TEXT = "MCTS with random rollouts"
RANDOM_TEXT = "Random mover"


class PlayerChoice(ttk.Combobox):
    """A drop-down of the trained networks of one game (plus the rollout search and the random mover
    if wanted). ``get_spec()`` returns what the services expect: a checkpoint path, ``rollout`` or
    ``random``."""

    def __init__(self, parent: tk.Misc, rollout: bool = True, random: bool = False, width: int = 34,
                 on_change: Callable[[], None] | None = None, game: str = DEFAULT_GAME):
        self.var = tk.StringVar()
        super().__init__(parent, textvariable=self.var, state="readonly", width=width)
        self.rollout, self.random, self.game = rollout, random, game
        self.options: list[tuple[str, str, int | None]] = []  # (spec, text, board size)
        if on_change:
            self.bind("<<ComboboxSelected>>", lambda e: on_change())

    def set_checkpoints(self, checkpoints: list[dict]) -> None:
        prev = self.get_spec()
        self.options = [(c["path"], f"{c['label']} ({c['board_size']}x{c['board_size']}, it {c.get('iteration', '?')})",
                         c.get("board_size")) for c in checkpoints
                        if not c.get("error") and game_of_item(c) == self.game]
        if self.rollout:
            self.options.append((ROLLOUT, ROLLOUT_TEXT, None))
        if self.random:
            self.options.append((RANDOM, RANDOM_TEXT, None))
        self.configure(values=[o[1] for o in self.options])
        if not self.set_spec(prev) and self.options:
            self.set_spec(self.options[0][0])

    def get_spec(self) -> str:
        text = self.var.get()
        return next((o[0] for o in self.options if o[1] == text), "")

    def set_spec(self, spec: str | None) -> bool:
        for o in self.options:
            if o[0] == spec:
                self.var.set(o[1])
                return True
        return False

    def label(self, spec: str | None = None) -> str:
        spec = spec if spec is not None else self.get_spec()
        if spec == ROLLOUT:
            return "rollout MCTS"
        if spec == RANDOM:
            return "random"
        text = next((o[1] for o in self.options if o[0] == spec), spec)
        return text.split(" (")[0]

    def size(self, spec: str | None = None) -> int | None:
        spec = spec if spec is not None else self.get_spec()
        return next((o[2] for o in self.options if o[0] == spec), None)

    def fit(self, size: int) -> str | None:
        """Keep a network that plays ``size``; otherwise switch to the best one of that size or to the
        rollout search. Returns a note about the switch."""
        cur = self.size()
        if not cur or cur == size:
            return None
        nets = [o for o in self.options if o[2] == size]
        pick = next((o for o in nets if o[0].endswith("/best.pt")), nets[0] if nets else None)
        if pick:
            self.set_spec(pick[0])
            return f"switched to {pick[1]}"
        if self.rollout:
            self.set_spec(ROLLOUT)
            return f"no network was trained on {size}x{size}: using the rollout search"
        return None


def of_game(items: list[dict], game: str) -> list[dict]:
    """The runs, checkpoints, templates or game files of ``game`` (older ones without a game are Hex)."""
    return [i for i in items if game_of_item(i) == game]


def run_checkpoint(checkpoints: list[dict], run: str) -> str | None:
    """The best (else latest, else newest) checkpoint of a training run."""
    mine = [c for c in checkpoints if not c.get("error") and c["path"].startswith(f"runs/{run}/checkpoints/")]
    for name in ("best", "latest"):
        hit = next((c for c in mine if c["name"] == name), None)
        if hit:
            return hit["path"]
    return max(mine, key=lambda c: c["modified"])["path"] if mine else None
