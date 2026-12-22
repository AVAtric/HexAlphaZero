"""The games HexAlphaZero can learn, behind one interface (see :mod:`hexzero.games.base`).

Every module named in ``GAME_MODULES`` defines a state class and a ``SPEC``; the registry below is
all the rest of the program knows about games. Runs, templates and files of versions before 1.4 have
no game and are Hex.
"""
from __future__ import annotations

from importlib import import_module

from .base import GameSpec, GameState, Look, Planning

GAME_MODULES = ("hex", "checkers", "chess", "reversi", "gomoku")   # the order of the game chooser
DEFAULT_GAME = "hex"

GAMES: dict[str, GameSpec] = {}
for _module in GAME_MODULES:
    _spec: GameSpec = import_module(f"{__name__}.{_module}").SPEC
    GAMES[_spec.name] = _spec


def get_game(name: str | None) -> GameSpec:
    """The game called ``name`` (``None``: Hex, the game of runs made before games could be chosen)."""
    try:
        return GAMES[name or DEFAULT_GAME]
    except KeyError:
        raise ValueError(f"unknown game {name!r} (choose {', '.join(GAMES)})") from None


def game_of(values: dict | None) -> str:
    """Game name of a configuration dictionary (``config.json``, a checkpoint's config, a template)."""
    return ((values or {}).get("game") or {}).get("name") or DEFAULT_GAME


def game_of_item(item: dict) -> str:
    """Game of a listed run, checkpoint, template, job or game file (older ones have none: Hex)."""
    return item.get("game") or (item.get("params") or {}).get("game") or DEFAULT_GAME


__all__ = ["DEFAULT_GAME", "GAMES", "GAME_MODULES", "GameSpec", "GameState", "Look", "Planning", "game_of",
           "game_of_item", "get_game"]
