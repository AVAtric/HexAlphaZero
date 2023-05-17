import numpy as np
from copy import deepcopy
from hex_engine import HexPosition

import torch
import torch.nn as nn


class MCTSNode:
    def __init__(self, state, action=None, parent=None):
        self.state = state
        self.parent = parent
        self.children = {}
        self.visit_count = 0
        self.total_reward = 0
        self.action = action
        self.prior = 0


class HexModel(nn.Module):
    def __init__(self, board_size, hidden_size=256):
        super(HexModel, self).__init__()
        self.board_size = board_size
        self.input_size = board_size * board_size
        self.hidden_size = hidden_size

        self.policy_net = nn.Sequential(
            nn.Linear(self.input_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.input_size),
            nn.Softmax(dim=-1),
        )

        self.value_net = nn.Sequential(
            nn.Linear(self.input_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, 1),
            nn.Tanh(),
        )

    def forward(self, board):
        policy = self.policy_net(board)
        value = self.value_net(board)
        return policy, value

    def predict(self, hex_position):
        board_tensor = torch.tensor(hex_position.board, dtype=torch.float32).flatten().unsqueeze(0)
        policy, value = self(board_tensor)
        return policy.squeeze().detach().numpy(), value.item()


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
        policy_logits, value = self.model.predict(state)
        policy = torch.softmax(policy_logits, dim=-1).detach().cpu().numpy()

        for action in legal_actions:
            action_index = state.action_to_index(action)
            child = MCTSNode(state.clone().play(action), parent=node)
            child.action = action
            child.prior = policy[action_index]
            node.children.append(child)

        return value, state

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
    def __init__(self, hex_position):
        self.hex_position = hex_position

    def is_terminal(self):
        return self.hex_position.winner != 0

    def legal_actions(self):
        return self.hex_position.get_action_space()

    def play(self, action):
        self.hex_position.move(action)
        return self

    def clone(self):
        cloned_position = HexPosition(size=self.hex_position.size)
        cloned_position.board = deepcopy(self.hex_position.board)
        cloned_position.player = self.hex_position.player
        cloned_position.winner = self.hex_position.winner
        cloned_position.history = deepcopy(self.hex_position.history)
        return HexMCTSWrapper(cloned_position)

    def action_to_index(self, action):
        return self.hex_position.coordinate_to_scalar(action)

    def reward(self):
        return self.hex_position.winner

    def current_player(self):
        return self.hex_position.player


class HexMCTSAgent:
    def __init__(self, model, num_simulations=800, exploration_constant=1.0, device="cpu"):
        self.model = model
        self.num_simulations = num_simulations
        self.exploration_constant = exploration_constant
        self.device = device

    def choose_action(self, hex_position):
        mcts = MCTS(self.model, self.num_simulations, self.exploration_constant, self.device)
        root_state = HexMCTSWrapper(hex_position)
        best_child = mcts.search(root_state)
        return best_child.action
