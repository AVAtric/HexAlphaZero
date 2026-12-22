import random

import numpy as np
import pytest

from hexzero.games.hex import HexState, action_to_str, get_geometry, str_to_action


def reference_winner(board: list[list[int]]) -> int:
    """Slow, independent win check: breadth-first search over the whole board from the start edge.
    Player +1 connects column 0 with the last column, player -1 row 0 with the last row."""
    n = len(board)
    for player in (1, -1):
        start = [(r, 0) for r in range(n)] if player == 1 else [(0, c) for c in range(n)]
        todo = [cell for cell in start if board[cell[0]][cell[1]] == player]
        seen = set(todo)
        while todo:
            r, c = todo.pop()
            if (c if player == 1 else r) == n - 1:
                return player
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1)):
                nb = (r + dr, c + dc)
                if 0 <= nb[0] < n and 0 <= nb[1] < n and nb not in seen and board[nb[0]][nb[1]] == player:
                    seen.add(nb)
                    todo.append(nb)
    return 0


@pytest.mark.parametrize("size", [2, 3, 5, 7, 9])
def test_random_games_agree_with_reference_search(size):
    rng = random.Random(size)
    for _ in range(40):
        board = [[0] * size for _ in range(size)]
        state, player = HexState(size), 1
        while reference_winner(board) == 0:
            r, c = rng.choice([(r, c) for r in range(size) for c in range(size) if board[r][c] == 0])
            board[r][c] = player
            player = -player
            state.play(r * size + c)
            assert state.winner == reference_winner(board)
            assert state.to_play == player
        assert state.is_terminal()


def test_illegal_moves_raise():
    s = HexState(3)
    s.play(0)
    with pytest.raises(ValueError):
        s.play(0)
    with pytest.raises(ValueError):
        s.play(9)


def test_canonical_transform_is_a_symmetry():
    """Playing the transposed, colour-swapped game must give the mirrored result."""
    size = 6
    geo = get_geometry(size)
    rng = random.Random(1)
    for _ in range(50):
        a, b = HexState(size), HexState(size)
        b.to_play = -1  # in game b, player -1 plays the role of player +1 on the transposed board
        while not a.is_terminal():
            move = rng.choice(a.legal_actions())
            a.play(move)
            b.play(int(geo.transpose_perm[move]))
        assert b.winner == -a.winner


def test_encode_is_from_player_to_move():
    s = HexState(4)
    s.play(1)  # player +1 at (0, 1); now player -1 to move
    enc = s.encode()
    # transposed: own (player -1) stones none, opponent stone at (1, 0)
    assert enc[0].sum() == 0
    assert enc[1][1, 0] == 1
    pi = np.arange(16, dtype=np.float32)
    assert np.array_equal(s.policy_to_canonical(s.policy_from_canonical(pi)), pi)


def test_random_playout_full_board_has_winner():
    rng = random.Random(0)
    for size in (2, 5, 8):
        s = HexState(size)
        for _ in range(20):
            assert s.random_playout_winner(rng) in (1, -1)


def test_from_board_and_notation():
    board = [[0] * 5 for _ in range(5)]
    board[2][0], board[0][3] = 1, -1
    s = HexState.from_board(board)
    assert s.to_play == 1 and s.num_moves == 2
    assert str_to_action("a3", 5) == 10
    assert action_to_str(10, 5) == "A3"
    with pytest.raises(ValueError):
        str_to_action("z1", 5)
