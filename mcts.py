import numpy as np
from copy import deepcopy
from hex_engine import HexPosition

import torch
import torch.nn as nn
import torch.nn.functional as F


def add_dirichlet_noise(prior_probs, legal_actions, alpha=0.03):
    noise = np.random.dirichlet([alpha] * len(legal_actions))
    prior_probs[legal_actions] = 0.75 * prior_probs[legal_actions] + 0.25 * noise
    return prior_probs


class MCTSNode:
    def __init__(self, state, action=None, parent=None):
        self.state = state
        self.parent = parent
        self.children = {}
        self.visit_count = 0
        self.total_reward = 0
        self.move_reward = 0
        self.action = action
        self.prior = 0


class HexModel(nn.Module):
    def __init__(self, board_size, num_channels=64):
        super(HexModel, self).__init__()
        self.board_size = board_size
        self.input_size = board_size * board_size

        self.conv1 = nn.Conv2d(1, num_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)

        self.policy_head = nn.Sequential(
            nn.Conv2d(num_channels, 1, kernel_size=1),
            nn.Flatten(),
            nn.Linear(self.input_size, self.input_size),
            nn.LogSoftmax(dim=-1),
        )

        self.value_head = nn.Sequential(
            nn.Conv2d(num_channels, 1, kernel_size=1),
            nn.Flatten(),
            nn.Linear(self.input_size, num_channels),
            nn.ReLU(),
            nn.Linear(num_channels, 1),
            nn.Tanh(),
        )

    def forward(self, board):
        x = board.view(-1, 1, self.board_size, self.board_size)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        policy = self.policy_head(x)
        value = self.value_head(x)

        return policy, value

    def predict(self, board, valid_actions):
        board_tensor = torch.tensor(board, dtype=torch.float32).unsqueeze(0)
        policy, value = self(board_tensor)
        policy_np = policy.squeeze().detach().numpy()

        # Set non-valid move probabilities to 0
        for i in range(len(policy_np)):
            if i not in valid_actions:
                policy_np[i] = 0

        # Normalize the probabilities of valid moves
        policy_np /= policy_np.sum()

        return policy_np, value.item()


class MCTS:
    def __init__(self, model, num_simulations=800, exploration_constant=1.0, device="cpu"):
        self.model = model
        self.num_simulations = num_simulations
        self.exploration_constant = exploration_constant
        self.device = device

    def search(self, root_state):
        root = MCTSNode(root_state)

        for _ in range(self.num_simulations):
            node, state = self._select(root)
            reward, next_state = self._expand(node, state)
            self._backpropagate(node, reward)

        return self._best_child(root, 0)

    def _select(self, node):
        state = node.state.clone()
        while not state.is_terminal():
            if not node.children:
                return node, state
            node = self._best_child(node, self.exploration_constant)
            state.play(node.action)

        return node, state

    def _expand(self, node, state):
        if state.is_terminal():
            return -state.reward(), None

        legal_actions = state.legal_actions()
        with torch.no_grad():
            policy_logits, value = self.model(
                torch.tensor(state.board, dtype=torch.float32).unsqueeze(0).to(self.device))

        legal_action_indices = [state.action_to_index(action) for action in legal_actions]
        policy = F.softmax(policy_logits[:, legal_action_indices], dim=-1).squeeze().cpu().numpy()

        # Add Dirichlet noise to the root node's prior probabilities
        if node.parent is None:
            policy = add_dirichlet_noise(policy, legal_actions)

        for idx, action in enumerate(legal_actions):
            child = MCTSNode(state.clone().play(action), parent=node)
            child.action = action
            child.prior = policy[idx]
            node.children.append(child)

        return value.item(), state

    def _backpropagate(self, node, reward):
        while node:
            node.visit_count += 1
            node.total_reward += reward
            reward = -reward
            node = node.parent

    def _best_child(self, node, exploration_constant):
        def uct_score(n):
            if n.visit_count == 0:
                return float("inf")
            q_value = n.total_reward / n.visit_count
            u_value = exploration_constant * n.prior * np.sqrt(node.visit_count) / (1 + n.visit_count)
            return q_value + u_value

        return max(node.children, key=uct_score)


class HexMCTSWrapper:
    def __init__(self, hex_position, q_agent):
        self.hex_position = hex_position
        self.q_agent = q_agent

    def is_terminal(self):
        return self.hex_position.winner != 0

    def legal_actions(self):
        return self.hex_position.get_action_space()

    def play(self, action):
        self.hex_position.move(action)
        if self.hex_position.winner != 0:
            return self

        if self.hex_position.player == -1:
            self.hex_position.move(
                self.hex_position.recode_coordinates(
                    self.q_agent.choose_action(self.hex_position.get_action_space(True))))
        else:
            self.hex_position.move(self.q_agent.choose_action(self.hex_position.get_action_space()))

        return self

    def clone(self):
        cloned_position = HexPosition(size=self.hex_position.size)
        cloned_position.board = deepcopy(self.hex_position.board)
        cloned_position.player = self.hex_position.player
        cloned_position.winner = self.hex_position.winner
        cloned_position.history = deepcopy(self.hex_position.history)
        return HexMCTSWrapper(cloned_position, self.q_agent)

    def action_to_index(self, action):
        return self.hex_position.coordinate_to_scalar(action)

    def reward(self):
        return self.hex_position.winner

    def current_player(self):
        return self.hex_position.player


class HexMCTSAgent:
    def __init__(self, model, q_agent, num_simulations=800, exploration_constant=1.0, device="cpu"):
        self.model = model
        self.q_agent = q_agent
        self.num_simulations = num_simulations
        self.exploration_constant = exploration_constant
        self.device = device

    def choose_action(self, hex_position):
        mcts = MCTS(self.model, self.num_simulations, self.exploration_constant, self.device)
        root_state = HexMCTSWrapper(hex_position, self.q_agent)
        best_child = mcts.search(root_state)
        return best_child.action
