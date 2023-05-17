import random
from copy import deepcopy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from hex_engine import HexPosition


class ActorCritic(nn.Module):
    def __init__(self, input_size, hidden_size, num_actions):
        super(ActorCritic, self).__init__()

        self.actor = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_actions),
            nn.Softmax(dim=-1)
        )

        self.critic = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):
        action_probs = self.actor(x)
        state_value = self.critic(x)
        return action_probs, state_value


class A2CAgent:
    def __init__(self, size, learning_rate=1e-3, gamma=0.99, hidden_size=128):
        self.hex_env = HexPosition()
        self.gamma = gamma
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = ActorCritic(size ** 2, hidden_size, size ** 2).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.losses = []

    def _board_to_tensor(self, board):
        return torch.tensor([board], dtype=torch.float32, device=self.device).view(1, -1)

    def choose_action(self, board, action_space, temperature=1.0):
        action_probs, _ = self.model(self._board_to_tensor(board))

        # Apply temperature scaling
        action_probs = action_probs / temperature

        valid_actions = [self.hex_env.coordinate_to_scalar(coord) for coord in action_space]
        valid_action_probs = action_probs[0, valid_actions]

        # Add epsilon to action probabilities to avoid NaN values
        epsilon = 1e-8
        valid_action_probs = valid_action_probs + epsilon

        distribution = Categorical(valid_action_probs)
        action = distribution.sample()
        return self.hex_env.scalar_to_coordinates(valid_actions[action.item()])

    def train_step(self, state, action, reward, next_state, done):
        state_tensor = self._board_to_tensor(state)
        next_state_tensor = self._board_to_tensor(next_state)

        action_probs, state_value = self.model(state_tensor)
        _, next_state_value = self.model(next_state_tensor)

        distribution = Categorical(action_probs)
        log_prob = distribution.log_prob(torch.tensor(self.hex_env.coordinate_to_scalar(action)).to(self.device))

        target_value = reward + (1 - done) * self.gamma * next_state_value.item()
        advantage = target_value - state_value

        policy_loss = -log_prob * advantage.detach()
        value_loss = 0.5 * advantage.pow(2)
        loss = policy_loss + value_loss

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.losses.append(loss.item())


def train_a2c_agent(agent, q_agent, num_episodes):
    for episode in range(num_episodes):
        action = None
        state = None
        env = HexPosition()
        env.reset()

        while env.winner == 0:
            action = agent.choose_action(env.board, env.get_action_space())
            state = deepcopy(env.board)
            env.move(action)
            if env.winner != 0:
                break
            valid_actions = [env.recode_coordinates(i) for i in env.get_action_space()]
            env.move(env.recode_coordinates(q_agent.choose_action(valid_actions)))

            if env.winner != 0:
                agent.train_step(state, action, 0, deepcopy(env.board), 0)

        if env.winner == 1:
            agent.train_step(state, action, 1, deepcopy(env.board), 1)
        else:
            agent.train_step(state, action, -1, deepcopy(env.board), 1)

        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1} completed")
