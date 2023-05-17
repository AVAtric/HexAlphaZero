import networkx as nx


def get_adjacent_coords(row, col):
    return [
        (row - 1, col),
        (row + 1, col),
        (row, col - 1),
        (row, col + 1),
        (row - 1, col + 1),
        (row + 1, col - 1),
    ]


def is_bridge(board, move):
    row, col = move
    player = board[row][col]
    size = len(board)
    directions = [
        (1, 0), (0, 1), (-1, 0), (0, -1), (-1, 1), (1, -1)
    ]

    bridges = [
        (r + dr, c + dc)
        for dr, dc in directions
        for r, c in [(row + dr, col + dc), (row + 2 * dr, col + 2 * dc)]
    ]

    return any(
        0 <= r < size and 0 <= c < size and board[r][c] == player
        for r, c in bridges
    )


def is_switchback(board, move):
    size = len(board)
    row, col = move
    player = board[row][col]

    if player == 0:
        return False

    # Check for switchback formation
    adjacent_opponent_coords = get_adjacent_coords(row, col)

    for r, c in adjacent_opponent_coords:
        if 0 <= r < size and 0 <= c < size and board[r][c] == -player:
            # Check if there are friendly stones on either side of the opponent's stone
            adjacent_friendly_coords = get_adjacent_coords(r, c)

            friendly_stones = 0

            for r2, c2 in adjacent_friendly_coords:
                if 0 <= r2 < size and 0 <= c2 < size and board[r2][c2] == player:
                    friendly_stones += 1

            if friendly_stones >= 2:
                return True

    return False


def is_ladder_escape(board, move):
    size = len(board)
    row, col = move
    player = board[row][col]

    if player == 0:
        return False

    # Ladder escape patterns
    escape_patterns = [
        [(row - 1, col - 1), (row - 1, col), (row - 2, col)],
        [(row + 1, col), (row + 1, col + 1), (row + 2, col + 1)],
        [(row, col - 1), (row + 1, col - 1), (row + 1, col - 2)],
        [(row - 1, col + 1), (row - 1, col + 2), (row - 2, col + 2)],
    ]

    for pattern in escape_patterns:
        if all(
                0 <= r < size and 0 <= c < size and board[r][c] == -player for r, c in pattern[:-1]
        ) and (0 <= pattern[-1][0] < size and 0 <= pattern[-1][1] < size and board[pattern[-1][0]][pattern[-1][1]]
               == player):
            return True

    return False


def is_ziggurat(board, move):
    size = len(board)
    row, col = move
    player = board[row][col]

    if player == 0:
        return False

    # Ziggurat patterns
    ziggurat_patterns = [
        [(row - 1, col), (row - 1, col - 1), (row, col - 1)],
        [(row - 1, col), (row - 1, col + 1), (row, col + 1)],
        [(row + 1, col), (row + 1, col - 1), (row, col - 1)],
        [(row + 1, col), (row + 1, col + 1), (row, col + 1)],
    ]

    for pattern in ziggurat_patterns:
        if all(0 <= r < size and 0 <= c < size and board[r][c] == player for r, c in pattern):
            return True

    return False


def is_pivoting_climbing(board, move):
    size = len(board)
    row, col = move
    player = board[row][col]

    if player == 0:
        return False

    # Pivoting and climbing patterns
    pivot_patterns = [
        [(row - 1, col), (row - 1, col - 1), (row, col - 1), (row + 1, col - 1)],
        [(row - 1, col), (row - 1, col + 1), (row, col + 1), (row + 1, col + 1)],
        [(row - 1, col - 1), (row, col - 1), (row + 1, col - 1), (row + 1, col)],
        [(row - 1, col + 1), (row, col + 1), (row + 1, col + 1), (row + 1, col)],
    ]

    for pattern in pivot_patterns:
        if all(0 <= r < size and 0 <= c < size and board[r][c] == player for r, c in pattern):
            return True

    return False


def create_board_graph(board):
    size = len(board)
    graph = nx.Graph()

    for row in range(size):
        for col in range(size):
            if board[row][col] != 0:
                graph.add_node((row, col), player=board[row][col])

    for row in range(size):
        for col in range(size):
            if board[row][col] != 0:
                for dr, dc in [(0, 1), (1, 1), (1, 0), (1, -1)]:
                    neighbor_row, neighbor_col = row + dr, col + dc
                    if (0 <= neighbor_row < size and 0 <= neighbor_col < size and
                            board[neighbor_row][neighbor_col] == board[row][col]):
                        graph.add_edge((row, col), (neighbor_row, neighbor_col))

    return graph


def is_template_intrusion_advanced(board, move):
    size = len(board)
    row, col = move
    player = board[row][col]

    if player == 0:
        return False

    g = create_board_graph(board)

    # Check for intrusion into the opponent's connected component
    opponent_connected_components = [cc for cc in nx.connected_components(g) if
                                     board[next(iter(cc))[0]][next(iter(cc))[1]] == -player]

    for component in opponent_connected_components:
        for opponent_move in component:
            for dr, dc in [(0, 1), (1, 1), (1, 0), (1, -1)]:
                neighbor_row, neighbor_col = opponent_move[0] + dr, opponent_move[1] + dc
                if (0 <= neighbor_row < size and 0 <= neighbor_col < size and
                        board[neighbor_row][neighbor_col] == player and
                        (neighbor_row, neighbor_col) == move):
                    return True

    return False


def is_toms_move(gameplay, move):
    size = len(gameplay)
    row, col = move
    player = gameplay[row][col]

    if player == 0:
        return False

    # Tom's Move occurs when a player plays adjacent to their own stone
    # in a direction that threatens to connect two edges.
    adjacent_coords = get_adjacent_coords(row, col)

    for r, c in adjacent_coords:
        if 0 <= r < size and 0 <= c < size and gameplay[r][c] == player:
            if player == 1:
                if (c == 0 and r < size - 1) or (c == size - 1 and r > 0):
                    return True
            else:  # player == -1
                if (r == 0 and c < size - 1) or (r == size - 1 and c > 0):
                    return True

    return False


def is_blocking(board, action):
    row, col = action
    player = board[row][col]
    size = len(board)

    opponent = -player
    neighbors = get_adjacent_coords(row, col)

    for r, c in neighbors:
        if 0 <= r < size and 0 <= c < size and board[r][c] == opponent:
            return True

    return False


def calc_beginner_reward(board, action, local_reward):
    if is_bridge(board, action):
        local_reward += 0.3
    if is_ziggurat(board, action):
        local_reward += 0.1
    if is_blocking(board, action):
        local_reward += 0.2

    return local_reward


def calc_average_reward(board, action, local_reward):
    if is_ladder_escape(board, action):
        local_reward += 0.1

    return local_reward


def calc_good_reward(board, action, local_reward):
    if is_pivoting_climbing(board, action):
        local_reward += 0.1
    if is_template_intrusion_advanced(board, action):
        local_reward += 0.2

    return local_reward


def calc_strong_reward(board, action, local_reward):
    if is_switchback(board, action):
        local_reward += 0.1
    if is_toms_move(board, action):
        local_reward += 0.1

    return local_reward


def calc_local_reward(reward_stage, board, action):
    local_reward = 0

    match reward_stage:
        case "Minimum":
            if is_bridge(board, action):
                local_reward = 0.1
        case "Beginner":
            local_reward = calc_beginner_reward(board, action, local_reward)
        case "Average":
            local_reward = calc_beginner_reward(board, action, local_reward)
            local_reward = calc_average_reward(board, action, local_reward)
        case "Good":
            local_reward = calc_beginner_reward(board, action, local_reward)
            local_reward = calc_average_reward(board, action, local_reward)
            local_reward = calc_good_reward(board, action, local_reward)
        case "Strong":
            local_reward = calc_beginner_reward(board, action, local_reward)
            local_reward = calc_average_reward(board, action, local_reward)
            local_reward = calc_good_reward(board, action, local_reward)
            local_reward = calc_strong_reward(board, action, local_reward)

    return local_reward
