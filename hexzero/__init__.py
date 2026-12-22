"""HexAlphaZero: an AlphaZero implementation for the board game Hex."""
from .config import Config, load_config
from .games.hex import HexState, action_to_str, str_to_action

__all__ = ["Config", "HexState", "action_to_str", "load_config", "str_to_action"]
__version__ = "1.4.0"  # PEP 440 (1.1.0b1 for a beta); set by packaging/release.py
