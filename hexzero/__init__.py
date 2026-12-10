"""HexAlphaZero: an AlphaZero implementation for the board game Hex."""
from .config import Config, load_config
from .game import HexState, action_to_str, str_to_action

__all__ = ["Config", "HexState", "action_to_str", "load_config", "str_to_action"]
__version__ = "1.0.0"  # PEP 440 (1.1.0b1 for a beta); packaging/version_tag.py gives the git tag
