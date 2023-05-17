from copy import deepcopy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from hex_engine import HexPosition
from helper import switch_players
from evaluation import calc_local_reward


class ActorCritic(nn.Module):
    """
    A neural network model for the Actor-Critic algorithm.
    """
    def __init__(self, input_size, hidden_size, num_actions):
        """
        Initialize the ActorCritic model with the given parameters.

        :param input_size: int, the size of the input layer (number of input features)
        :param hidden_size: int, the size of the hidden layers
        :param num_actions: int, the number of possible actions
        """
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

    def save(self, actor_file, critic_file):
        torch.save(self.actor, actor_file)
        torch.save(self.critic, critic_file)

    def load(self, actor_file, critic_file):
        self.actor = torch.load(actor_file)
        self.critic = torch.load(critic_file)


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
        self.losses.append(abs(loss.item()))

    def save(self, actor_file, critic_file):
        self.model.save(actor_file, critic_file)

    def load(self, actor_file, critic_file):
        self.model.load(actor_file, critic_file)


def train_a2c_agent(agent, q_agent, episodes, reward_stage="Strong"):
    white_player = "a2c"
    black_player = "q"

    for episode in range(episodes):
        white_player, black_player = switch_players(episode, white_player, black_player)

        action = None
        state = None
        next_state = None
        env = HexPosition()
        env.reset()
        move_count = 0
        local_reward = 0

        while env.winner == 0:
            move_count += 1
            if (white_player == "a2c" and env.player == 1) or \
                    (black_player == "a2c" and env.player == -1):
                next_state = None
                if white_player == "a2c":
                    state = deepcopy(env.board)
                    action = agent.choose_action(state, env.get_action_space())
                else:
                    state = env.recode_black_as_white()
                    action = agent.choose_action(state, env.get_action_space(True))
                    action = env.recode_coordinates(action)

                env.move(action)

                local_reward = calc_local_reward(reward_stage, env.board, action)

            elif (white_player == "q" and env.player == 1) or \
                    (black_player == "q" and env.player == -1):
                q_action = q_agent.choose_action(env.get_action_space() if white_player == "q" else
                                                 env.get_action_space(True))

                if black_player == "q":
                    env.move(env.recode_coordinates(q_action))
                else:
                    env.move(q_action)

                if black_player == "a2c":
                    next_state = env.recode_black_as_white()
                else:
                    next_state = deepcopy(env.board)

            if env.winner == 0 and state is not None and next_state is not None and local_reward != 0:
                if black_player == "a2c":
                    action = env.recode_coordinates(action)
                agent.train_step(state, action, local_reward, next_state, 0)

        if next_state is None:
            if black_player == "a2c":
                next_state = env.recode_black_as_white()
            else:
                next_state = deepcopy(env.board)

        if black_player == "a2c":
            action = env.recode_coordinates(action)

        if env.winner == 1:
            agent.train_step(state, action, 1, next_state, 1)
        else:
            agent.train_step(state, action, -1, next_state, 1)

        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1} completed | Current loss {agent.losses[-1]}")

    return agent
