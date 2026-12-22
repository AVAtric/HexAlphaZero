"""The contract every game in the registry keeps. A new game in ``hexzero/games/`` is checked by these
tests without writing any of its own: random games to the end, the canonical view, the network
encoding, the legal-move pruning of the trainer, notation, set-up positions, templates, pictures and
symmetry augmentation."""
import random

import numpy as np
import pytest
import torch

from hexzero.config import config_from_dict, validate
from hexzero.games import DEFAULT_GAME, GAME_MODULES, GAMES, game_of, game_of_item, get_game
from hexzero.replay_buffer import ReplayBuffer
from hexzero.templates import BASE_TEMPLATES, TemplateStore
from hexzero.trainer import illegal_moves

SPECS = [GAMES[name] for name in GAMES]
IDS = [spec.name for spec in SPECS]


def random_states(spec, size: int, games: int = 3, seed: int = 0):
    """Every position of a few random games, the finished ones included."""
    rng = random.Random(seed)
    for _ in range(games):
        state = spec.new(size)
        yield state.copy()
        while not state.is_terminal():
            state.play(rng.choice(state.legal_actions()))
            yield state.copy()


def test_registry_lists_every_module_once():
    assert list(GAMES) == list(GAME_MODULES) and DEFAULT_GAME in GAMES
    assert get_game(None).name == DEFAULT_GAME == game_of({}) == game_of_item({})
    with pytest.raises(ValueError):
        get_game("go")


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_random_games_keep_the_state_contract(spec):
    for size in spec.sizes[:2]:
        n2 = size * size
        for state in random_states(spec, size):
            assert state.num_actions == spec.num_actions(size)
            assert state.size == size and len(state.board) == n2
            if state.is_terminal():
                assert state.legal_actions() == [] and state.terminal_value() in (-1.0, 0.0, 1.0)
                assert state.terminal_value() == state.winner * state.to_play
                if not spec.draws:
                    assert state.winner != 0
                continue
            legal = state.legal_actions()
            assert legal and len(set(legal)) == len(legal) and all(0 <= a < state.num_actions for a in legal)
            mask = state.legal_mask()
            assert mask.sum() == len(legal) and mask[legal].all()
            planes = state.encode()
            assert planes.shape == (spec.planes, size, size) and planes.dtype == np.int8
            # the canonical policy mapping is a permutation that round-trips
            p = np.random.default_rng(0).random(state.num_actions).astype(np.float32)
            assert np.allclose(state.policy_from_canonical(state.policy_to_canonical(p)), p)
            assert sorted(state.policy_to_canonical(p)) == sorted(p)
            # a copy is independent
            c = state.copy()
            c.play(legal[0])
            assert state.legal_actions() == legal


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_pruning_never_removes_a_legal_move(spec):
    """The trainer masks moves the game marks impossible from the planes alone: a legal move must
    never be among them, or the network could not learn it."""
    size = spec.sizes[0]
    states = [s for s in random_states(spec, size, games=4, seed=1) if not s.is_terminal()]
    planes = torch.from_numpy(np.stack([s.encode() for s in states]).astype(np.float32))
    illegal = illegal_moves(spec.name, planes)
    if illegal is None:
        return
    for s, row in zip(states, illegal):
        canonical = s.policy_to_canonical(s.legal_mask().astype(np.float32)) > 0
        assert not (row.numpy() & canonical).any()


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_notation_round_trips(spec):
    size = spec.default_size
    for state in random_states(spec, size, games=1, seed=2):
        for a in state.legal_actions():
            assert spec.parse_move(spec.move_name(a, size), size) == a
            assert spec.move_text(state, a)
    assert spec.notation and spec.rules


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_set_up_positions_rebuild_the_game(spec):
    size = spec.sizes[0]
    for state in list(random_states(spec, size, games=1, seed=3))[::5]:
        if state.is_terminal():
            continue
        rebuilt = spec.from_board(state.board, size, state.to_play)
        assert rebuilt.board == state.board and rebuilt.to_play == state.to_play
        assert rebuilt.legal_actions()  # history (castling rights, a capture in progress) may differ


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_every_game_has_templates_pictures_and_planning(spec):
    store = TemplateStore(__import__("pathlib").Path(__file__).resolve().parents[1])
    names = [t for t in BASE_TEMPLATES if game_of(store.read(t)["values"]) == spec.name]
    assert spec.planning.default_template in names
    for name in names:
        values = store.read(name)["values"]
        cfg = config_from_dict(values)
        validate(cfg)
        assert (cfg.model.input_planes, cfg.model.policy_planes) == (spec.input_planes, spec.policy_planes)
    from hexzero.desktop.pieces import PieceImages
    assert set(spec.look.pieces.values()) <= set(PieceImages().names())
    assert {v for v, _ in spec.look.setup} <= set(spec.look.pieces)
    for size in spec.sizes:
        assert spec.size_ok(size) and spec.board_text(size) and spec.planning.expectation(size)
        assert 0 < spec.dirichlet_alpha(size) <= 10 and spec.planning.temperature(size) >= 1
    assert set(spec.planning.sizes) <= set(spec.sizes)


@pytest.mark.parametrize("spec", [s for s in SPECS if s.symmetry != "none"], ids=lambda s: s.name)
def test_symmetry_augmentation_keeps_moves_with_their_positions(spec):
    """An augmented sample is a real position of the game with its policy moved along: the policy's
    mass stays on squares that are empty in the transformed planes."""
    size = spec.sizes[1] if len(spec.sizes) > 1 else spec.sizes[0]
    states = [s for s in random_states(spec, size, games=2, seed=4) if not s.is_terminal()]
    buf = ReplayBuffer(len(states), size, spec.planes, spec.num_actions(size), spec.symmetry)
    planes = np.stack([s.encode() for s in states])
    policy = np.stack([s.policy_to_canonical(s.legal_mask().astype(np.float32)) for s in states])
    buf.add(planes, policy / policy.sum(1, keepdims=True), np.zeros(len(states), np.float32), 0)
    x, p, _ = buf.sample(256, np.random.default_rng(0))
    occupied = (x[:, 0] + x[:, 1]).flatten(1) > 0
    assert not (p[occupied] > 0).any()
    assert torch.allclose(p.sum(1), torch.ones(len(p)))


def test_moves_are_read_as_players_write_them():
    chess = get_game("chess")
    s = chess.new(8)
    for text in ("e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6", "0-0"):
        s.play(chess.parse_move(text, 8, s))
    assert chess.move_text(s, chess.parse_move("Bc5", 8, s)) == "Bc5"
    with pytest.raises(ValueError):
        chess.parse_move("Qh5", 8, s)  # no black queen move to h5 here
    with pytest.raises(ValueError):
        chess.parse_move("e4", 8)  # standard notation needs the position
    reversi = get_game("reversi")
    r = reversi.new(10)
    assert reversi.parse_move("d5", 10, r) == reversi.parse_move("d5", 10)
