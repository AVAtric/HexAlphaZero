"""Application services of a HexAlphaZero project, independent of any user interface.

The desktop GUI (:mod:`hexzero.desktop`) and the tests use them directly, in the same process:

    services = Services(root)
    services.training.start("hex7", "my-run", resume=False, overrides=[])
"""
from __future__ import annotations

from pathlib import Path

from .analysis import Analyzer
from .common import RANDOM, ROLLOUT, ServiceError, available_devices
from .jobs import JobManager
from .template_service import TemplateService
from .training import TrainingManager
from .workspace import Workspace, opening_statistics

__all__ = ["RANDOM", "ROLLOUT", "Analyzer", "JobManager", "ServiceError", "Services", "TemplateService",
           "TrainingManager", "Workspace", "available_devices", "opening_statistics"]


class Services:
    """Everything the user interface needs for one project folder."""

    def __init__(self, root: Path):
        self.ws = Workspace(root)
        self.training = TrainingManager(self.ws)
        self.analyzer = Analyzer(self.ws)
        self.jobs = JobManager(self.ws, self.analyzer)
        self.templates = TemplateService(self.ws)

    @property
    def root(self) -> Path:
        return self.ws.root

    def run_detail(self, name: str) -> dict:
        return {**self.ws.run_detail(name), "pending_device": self.training.pending_device.get(name)}

    def save_game(self, title: str, size: int, moves: list[int], winner: int, players: list[str],
                  game: str = "hex") -> str:
        return self.ws.save_games("play", title, size,
                                  [{"moves": moves, "winner": winner, "players": players, "opening": 0}],
                                  game=game)
