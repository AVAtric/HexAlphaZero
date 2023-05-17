import networkx as nx


def is_basic_blocking(board, move):
    def get_adjacent_cells(size, coordinates):
        row, col = coordinates
        adjacent_cells = [
            (row - 1, col),
            (row + 1, col),
            (row, col - 1),
            (row, col + 1),
            (row - 1, col + 1),
            (row + 1, col - 1),
        ]
        return [(r, c) for r, c in adjacent_cells if 0 <= r < size and 0 <= c < size]

    size = len(board)
    adjacent_cells = get_adjacent_cells(size, move)

    if adjacent_cells and all(board[r][c] != 0 for r, c in adjacent_cells):
        return True

    return False


def is_connecting_move_with_opponent(hex_position, action):
    size = len(hex_position.board)
    row, col = action
    player = hex_position.board[row][col]

    if player == 0 or row < 0 or col < 0 or row >= size or col >= size:
        return False, 0

    neighbours = [(row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1),
                  (row - 1, col + 1), (row + 1, col - 1)]

    connecting_moves = []
    for neighbour in neighbours:
        n_row, n_col = neighbour
        if 0 <= n_row < size and 0 <= n_col < size:
            if hex_position.board[n_row][n_col] == player:
                connecting_moves.append((n_row, n_col))

    if not connecting_moves:
        return False, 0

    reward = 0
    for move in connecting_moves:
        if is_blocking_opponent_move(hex_position, move):
            reward += 1

    return True, reward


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
    adjacent_opponent_coords = [
        (row - 1, col),
        (row + 1, col),
        (row, col - 1),
        (row, col + 1),
        (row - 1, col + 1),
        (row + 1, col - 1),
    ]

    for r, c in adjacent_opponent_coords:
        if 0 <= r < size and 0 <= c < size and board[r][c] == -player:
            # Check if there are friendly stones on either side of the opponent's stone
            adjacent_friendly_coords = [
                (r - 1, c),
                (r + 1, c),
                (r, c - 1),
                (r, c + 1),
                (r - 1, c + 1),
                (r + 1, c - 1),
            ]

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
    G = nx.Graph()

    for row in range(size):
        for col in range(size):
            if board[row][col] != 0:
                G.add_node((row, col), player=board[row][col])

    for row in range(size):
        for col in range(size):
            if board[row][col] != 0:
                for dr, dc in [(0, 1), (1, 1), (1, 0), (1, -1)]:
                    neighbor_row, neighbor_col = row + dr, col + dc
                    if (0 <= neighbor_row < size and 0 <= neighbor_col < size and
                            board[neighbor_row][neighbor_col] == board[row][col]):
                        G.add_edge((row, col), (neighbor_row, neighbor_col))

    return G


def is_template_intrusion_advanced(board, move):
    size = len(board)
    row, col = move
    player = board[row][col]

    if player == 0:
        return False

    G = create_board_graph(board)

    # Check for intrusion into the opponent's connected component
    opponent_connected_components = [cc for cc in nx.connected_components(G) if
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
    adjacent_coords = [
        (row - 1, col),
        (row + 1, col),
        (row, col - 1),
        (row, col + 1),
        (row - 1, col + 1),
        (row + 1, col - 1),
    ]

    for r, c in adjacent_coords:
        if 0 <= r < size and 0 <= c < size and gameplay[r][c] == player:
            if player == 1:
                if (c == 0 and r < size - 1) or (c == size - 1 and r > 0):
                    return True
            else:  # player == -1
                if (r == 0 and c < size - 1) or (r == size - 1 and c > 0):
                    return True

    return False


def is_correct_direction(hex_position, action):
    # Get the player's current stone
    row, col = action
    player = hex_position.board[row][col]

    # Get all the positions of the player's stones
    player_positions = [(i, j) for i in range(hex_position.size) for j in range(hex_position.size) if
                        hex_position.board[i][j] == player]

    # If there are no stones of the current player on the board yet
    if not player_positions:
        return False

    if player == 1:  # White player
        # Get the maximum column index of all the white stones
        max_column_index = max(column for row, column in player_positions)

        # If the action is to place a stone in a column to the right of all existing white stones
        if action[1] > max_column_index:
            return True
        else:
            return False
    else:  # Black player
        # Get the maximum row index of all the black stones
        max_row_index = max(row for row, column in player_positions)

        # If the action is to place a stone in a row below all existing black stones
        if action[0] > max_row_index:
            return True
        else:
            return False


def is_connecting_move(board, action):
    row, col = action
    player = board[row][col]

    # Check for out of bounds and return False immediately if so
    if player == 0 or row < 0 or col < 0 or row >= len(board) or col >= len(board):
        return False

    # Define the coordinates of neighbouring cells
    neighbours = [(row-1, col), (row+1, col), (row, col-1), (row, col+1),
                  (row-1, col+1), (row+1, col-1)]

    # Check each neighbouring cell to see if it is the same player
    for neighbour in neighbours:
        n_row, n_col = neighbour
        if 0 <= n_row < len(board) and 0 <= n_col < len(board):
            if board[n_row][n_col] == player:
                return True

    return False


def is_blocking_opponent_move(hex_position, action):
    row, col = action
    player = hex_position.board[row][col]
    size = hex_position.size

    if row < 0 or col < 0 or row >= size or col >= size:
        return False

    opponent = -player
    neighbors = [
        (row - 1, col),
        (row + 1, col),
        (row, col - 1),
        (row, col + 1),
        (row - 1, col + 1),
        (row + 1, col - 1),
    ]

    for r, c in neighbors:
        if 0 <= r < size and 0 <= c < size and hex_position.board[r][c] == opponent:
            return True

    return False


def calculate_move_reward(hex_position, action, local_reward=0):
    if local_reward < 0:
        return local_reward
    else:
        local_reward = 0

    # Check if the move is in the correct direction and give a small reward if it is
    if is_correct_direction(hex_position, action):
        local_reward += 0.1

    if is_template_intrusion_advanced(hex_position.board, action):
        local_reward += 0.2  # rewarding the formation of templates

    if is_bridge(hex_position.board, action):
        local_reward += 0.3  # bridges are a powerful formation

    if is_toms_move(hex_position.board, action):
        local_reward += 0.1

    # Small boards bad!
    if is_ziggurat(hex_position.board, action):
        local_reward += 0.1

    if is_basic_blocking(hex_position.board, action):
        local_reward += 0.2  # rewarding blocking moves

    if is_pivoting_climbing(hex_position.board, action):
        local_reward += 0.1

    connecting_move, opponent_reward = is_connecting_move_with_opponent(hex_position, action)
    if connecting_move:
        local_reward += 0.1 * opponent_reward  # rewarding connecting moves that also block the opponent

    return local_reward


def move_count_punishment(moves_count, max_moves, local_reward):
    if moves_count >= max_moves:
        if local_reward >= 0:
            local_reward = -0.1
        else:
            local_reward += -0.1

    return local_reward


def calc_local_reward(reward_stage, board, action, move_count):
    local_reward = 0

    match reward_stage:
        case "Beginner":
            if is_bridge(board, action):
                local_reward += 0.3
            if is_ziggurat(board, action):
                local_reward += 0.1
            if is_basic_blocking(board, action):
                local_reward += 0.2
        case "Average":
            if is_bridge(board, action):
                local_reward += 0.3
            if is_ziggurat(board, action):
                local_reward += 0.1
            if is_basic_blocking(board, action):
                local_reward += 0.2
            if is_ladder_escape(board, action):
                local_reward += 0.1
            if move_count > 22:
                local_reward = -0.1
        case "Good":
            if is_bridge(board, action):
                local_reward += 0.3
            if is_ziggurat(board, action):
                local_reward += 0.1
            if is_basic_blocking(board, action):
                local_reward += 0.2
            if is_ladder_escape(board, action):
                local_reward += 0.1
            if is_pivoting_climbing(board, action):
                local_reward += 0.1
            if is_template_intrusion_advanced(board, action):
                local_reward += 0.2
            if move_count > 22:
                local_reward = -0.1
        case "Strong":
            if is_bridge(board, action):
                local_reward += 0.3
            if is_ziggurat(board, action):
                local_reward += 0.1
            if is_basic_blocking(board, action):
                local_reward += 0.2
            if is_ladder_escape(board, action):
                local_reward += 0.1
            if is_pivoting_climbing(board, action):
                local_reward += 0.1
            if is_template_intrusion_advanced(board, action):
                local_reward += 0.2
            if is_switchback(board, action):
                local_reward += 0.1
            if is_toms_move(board, action):
                local_reward += 0.1
            if move_count > 22:
                local_reward = -0.1

    return local_reward
