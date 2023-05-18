from pathlib import Path

from copy import deepcopy

import datetime

import numpy as np
import pickle

import torch

from q_agent import QAgent, EpsilonGreedySelector
from hex_engine import HexPosition
from a2c_agent import A2CAgent, train_a2c_agent
from helper import train_stage, plot_losses, read_config, \
    get_replays, train_hex_model, select_database
from mcts import HexModel


def write_plays(name, plays):
    with open(f'{name}_{datetime.datetime.now().strftime("%Y%m%d%H%M")}.pkl', 'wb') as f:
        pickle.dump(plays, f)


def load_plays(name):
    with open(name, 'rb') as f:
        return pickle.load(f)


def load_all_plays(path):
    unique_plays = {}
    for file in path:
        for gameplay, moves, winner in load_plays(file):
            hashable_gameplay = pickle.dumps((deepcopy(gameplay), deepcopy(moves), winner))
            unique_plays[hashable_gameplay] = (deepcopy(gameplay), deepcopy(moves), winner)

    return unique_plays


def train_q_agent(agent, base_epsilon, decay, pre_train=True):
    if pre_train:
        agent = train_stage(agent, 4, 3000, decay, "Minimum")
        plot_losses(agent.losses, "Q Agent Stage 1", True)
        agent.losses = []

        agent = train_stage(agent, 5, 3000, decay, "Minimum")
        plot_losses(agent.losses, "Q Agent Stage 2", True)
        agent.losses = []

        agent = train_stage(agent, 6, 1000, decay, "Minimum")
        plot_losses(agent.losses, "Q Agent Stage 3", True)
        agent.losses = []

        agent.action_selector.epsilon = base_epsilon
        agent = train_stage(agent, 6, 1000, decay, "Beginner")
        plot_losses(agent.losses, "Q Agent Stage 4", True)
        agent.losses = []

        agent.action_selector.epsilon = base_epsilon
        agent = train_stage(agent, 6, 1000, decay, "Average")
        plot_losses(agent.losses, "Q Agent Stage 5", True)
        agent.losses = []

    agent.action_selector.epsilon = base_epsilon
    average = train_stage(deepcopy(agent), 7, 1000, decay, "Average")
    plot_losses(average.losses, "Q Agent Stage Average", True)
    average.losses = []

    average.action_selector.epsilon = base_epsilon
    good = train_stage(deepcopy(average), 7, 1000, decay, "Good")
    plot_losses(good.losses, "Q Agent Stage Good", True)
    good.losses = []

    good.action_selector.epsilon = base_epsilon
    strong = train_stage(deepcopy(good), 7, 1000, decay, "Strong")
    plot_losses(strong.losses, "Q Agent Stage Strong", True)
    strong.losses = []

    return average, good, strong


def pre_train_a2c(agent, size):
    agent = train_stage(agent, size, 10000, 0, "Minimum", "a2c")
    plot_losses(agent.losses, "A2C Agent pre-train Minimum", True)
    agent.losses = []

    agent = train_stage(agent, size, 10000, 0, "Beginner", "a2c")
    plot_losses(agent.losses, "A2C Agent pre-train Beginner", True)
    agent.losses = []

    agent = train_stage(agent, size, 10000, 0, "Average", "a2c")
    plot_losses(agent.losses, "A2C Agent pre-train Average", True)
    agent.losses = []

    agent = train_stage(agent, size, 10000, 0, "Good", "a2c")
    plot_losses(agent.losses, "A2C Agent pre-train Good", True)
    agent.losses = []

    agent = train_stage(agent, size, 10000, 0, "Strong", "a2c")
    plot_losses(agent.losses, "A2C Agent pre-train Strong", True)
    agent.losses = []

    return agent


def main_train_a2c(agent, average, good, strong):
    agent = train_a2c_agent(agent, average, 10000, "Beginner",)
    plot_losses(agent.losses, "A2C Agent Beginner", True)
    agent.losses = []

    agent = train_a2c_agent(agent, good, 10000, "Average")
    plot_losses(agent.losses, "A2C Agent Average", True)
    agent.losses = []

    agent = train_a2c_agent(agent, strong, 10000, "Good")
    plot_losses(agent.losses, "A2C Agent Good", True)
    agent.losses = []

    agent = train_a2c_agent(agent, strong, 10000, "Strong")
    plot_losses(agent.losses, "A2C Agent Strong", True)
    agent.losses = []

    return agent


def test_agents(q, a2c):
    env = HexPosition()

    def q_agent_func(_, values):
        if len(values) % 2 == 0:
            return env.recode_coordinates(q.choose_action([env.recode_coordinates(i) for i in values]))
        else:
            return q.choose_action(values)

    def a2c_agent_func(state, values):
        if len(values) % 2 == 0:
            env.board = state
            return env.recode_coordinates(a2c.choose_action(env.recode_black_as_white(),
                                                            env.get_action_space(True)))
        else:
            return a2c.choose_action(state, values)

    env.human_vs_machine(human_player=1, machine=q_agent_func)
    env.human_vs_machine(human_player=-1, machine=q_agent_func)
    env.human_vs_machine(human_player=1, machine=a2c_agent_func)
    env.human_vs_machine(human_player=-1, machine=a2c_agent_func)


def softmax(x):
    e_x = np.exp(x - np.max(x))
    e_x *= (x != 0)

    x_sum = e_x.sum()

    if x_sum == 0:
        x_sum = 1.0

    return e_x / x_sum


def prepare_data(replays):
    env = HexPosition()
    boards = {}
    policies = {}
    values = {}

    for replay in replays:
        gameplay = replay['gameplay']
        moves = replay['moves']
        winner = replay['winner']

        for idx, move in enumerate(moves):
            if idx % 2 != 0:
                env.board = gameplay[idx]
                gameplay[idx] = env.recode_black_as_white()
                move = env.recode_coordinates(move)

            hashable_gameplay = pickle.dumps(gameplay[idx])
            if hashable_gameplay not in boards:
                boards[hashable_gameplay] = np.array(gameplay[idx], dtype=np.float32)

            if hashable_gameplay not in policies:
                policy = np.zeros(env.size ** 2)
            else:
                policy = policies[hashable_gameplay]

            if winner == 1 and idx % 2 == 0:
                policy[move[0] * env.size + move[1]] += 1
            elif winner == -1 and idx % 2 != 0:
                policy[move[0] * env.size + move[1]] += 1
            else:
                policy[move[0] * env.size + move[1]] += -1

            policies[hashable_gameplay] = policy
            values[hashable_gameplay] = 1

    for gameplay, policy in policies.items():
        negative_values_count = np.sum(policy < 0)  # Count negative values in policy
        positive_values_count = np.sum(policy > 0)  # Count positive values in policy

        if np.sum(policy) < 0 and negative_values_count > positive_values_count:
            # If the sum of policy values is negative and there are more negative than positive values
            policies[gameplay] = -policies[gameplay]  # Invert the policy probabilities
            values[gameplay] = -1  # Assign a value of -1 to the losing state

    boards = torch.tensor(np.stack(list(boards.values())), dtype=torch.float32)
    policies = torch.tensor(np.stack([softmax(v) for v in policies.values()]), dtype=torch.float32)
    values = torch.tensor(np.stack(list(values.values())).reshape(-1, 1), dtype=torch.float32)

    return boards, policies, values


if __name__ == '__main__':
    conf = read_config()

    board_size = int(conf['size'])
    epsilon_decay = float(conf['epsilon_decay'])
    mcts_simulations = int(conf['simulations_count'])
    mcts_max_iterations = int(conf['max_iterations'])
    mcts_timeout = float(conf["simulation_timeout"])
    exploration_weight = float(conf["exploration_weight"])
    target_update_freq = float(conf["target_update_freq"])
    learning_rate = float(conf['learning_rate'])
    gamma = float(conf['gamma'])
    epsilon = float(conf['epsilon'])
    decay_factor = float(conf['decay_factor'])
    hidden_size = int(conf['hidden_size'])
    lambd = float(conf['lamda'])
    episodes = 1000

    q_agent_file = Path("q_agent.pt")
    a2c_agent_actor_file = Path("actor-a2c_agent.pt")
    a2c_agent_critic_file = Path("critic-a2c_agent.pt")

    model = HexModel(board_size)
    mcts_model = train_hex_model(model, prepare_data(get_replays(select_database(conf))),
                                 prepare_data(get_replays(select_database(conf, False))))

    # mcts_agent = pre_train_mcts(board_size, select_database(conf), select_database(conf, False))
    q_agent = QAgent(board_size, 3e-4, 0.98, EpsilonGreedySelector(epsilon))
    a2c_agent = A2CAgent(board_size, learning_rate, gamma, lambd, hidden_size)

    if q_agent_file.is_file():
        print(f"Q-Agent model loading...")
        q_agent.load(q_agent_file)

    if a2c_agent_actor_file.is_file() and a2c_agent_critic_file.is_file():
        print(f"A2C Agent model loading...")
        a2c_agent.load(a2c_agent_actor_file, a2c_agent_critic_file)

    q_average, q_good, q_strong = train_q_agent(q_agent, epsilon, decay_factor)

    a2c_agent = pre_train_a2c(a2c_agent, board_size)

    a2c_agent = main_train_a2c(a2c_agent, q_average, q_good, q_strong)

    print(f"Saving agents...")
    q_strong.save(q_agent_file)
    a2c_agent.save(a2c_agent_actor_file, a2c_agent_critic_file)

    test_agents(q_strong, a2c_agent)
