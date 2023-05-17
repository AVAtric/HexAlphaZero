import torch
import numpy as np


class EpsilonGreedySelector:
    def __init__(self, epsilon):
        self.epsilon = epsilon

    def select_action(self, q_values, valid_actions):
        if np.random.uniform(0, 1) < self.epsilon:
            return valid_actions[np.random.randint(len(valid_actions))]
        else:
            return valid_actions[np.argmax(q_values)]

    def decay_epsilon(self, decay_factor, min_epsilon=0.01):
        self.epsilon = max(self.epsilon * decay_factor, min_epsilon)


class QAgent:
    def __init__(self, board_size, lr, gamma, selector):
        self.lr = lr
        self.gamma = gamma
        self.action_selector = selector
        self.q_table = torch.zeros(board_size, board_size)
        self.losses = []

    def choose_action(self, action_space):
        q_values = [self.q_table[i][j] for i, j in action_space]
        action = self.action_selector.select_action(q_values, action_space)
        return action

    def best_action(self, valid_actions):
        q_values = [self.q_table[i][j] for i, j in valid_actions]
        max_q_value = max(q_values)
        best_action_index = q_values.index(max_q_value)
        return valid_actions[best_action_index]

    def update(self, action, reward, valid_actions):
        i, j = action
        current_q = self.q_table[i][j]

        next_q = 0
        if valid_actions:
            next_action = self.best_action(valid_actions)
            next_i, next_j = next_action
            next_q = self.q_table[next_i][next_j]

        self.q_table[i][j] = current_q + self.lr * (reward + self.gamma * next_q - current_q)

        loss = abs(current_q - next_q)
        self.losses.append(loss)

    def decay_epsilon(self, decay_factor):
        self.action_selector.decay_epsilon(decay_factor)

    def save(self, filename):
        torch.save(self.q_table, filename)

    def load(self, filename):
        self.q_table = torch.load(filename)
