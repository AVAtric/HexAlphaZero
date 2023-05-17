import random
from pathlib import Path

import matplotlib.pyplot as plt
import datetime
from copy import deepcopy

from q_agent import QAgent, EpsilonGreedySelector
from mcts import MCTS
from hex_engine import HexPosition
from evaluation import move_count_punishment, calculate_move_reward, calc_local_reward
from a2c_agent import A2CAgent, train_a2c_agent
from helper import switch_players


def train_stage(q_agent, size, episodes, decay_factor, reward_stage):
    env = HexPosition(size=size)

    white_player = "q"
    black_player = "random"

    for episode in range(episodes):
        white_player, black_player = switch_players(episode, white_player, black_player)

        env.reset()
        q_action = None
        local_reward = 0
        move_count = 0

        while env.winner == 0:
            move_count += 1
            if (white_player == "q" and env.player == 1) or \
                    (black_player == "q" and env.player == -1):

                valid_actions = get_valid_actions(env)
                q_action = q_agent.choose_action(valid_actions)
                if env.player == -1:
                    q_action = env.recode_coordinates(q_action)

                env.move(q_action)

                local_reward = calc_local_reward(reward_stage, env.board, q_action, move_count)
            elif (white_player == "random" and env.player == 1) or \
                 (black_player == "random" and env.player == -1):
                env.move(random.choice(env.get_action_space()))

                if q_action is not None and local_reward != 0:
                    q_agent.update(q_action, local_reward, env.get_action_space())

        if ("q" == white_player and env.winner == 1) or \
                ("q" == black_player and env.winner == -1):
            reward = 1
        else:
            reward = -1

        q_agent.update(q_action, reward, env.get_action_space())
        q_agent.action_selector.decay_epsilon(decay_factor)

        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1} completed")

    return q_agent


def train_q_agent(q_agent, episodes, decay_factor):
    env = HexPosition()
    opponent = deepcopy(q_agent)

    white_player = "mcts"
    black_player = "q"

    for episode in range(episodes):
        white_player, black_player = switch_players(episode, white_player, black_player)

        env.reset()
        q_action = None
        local_reward = 0
        moves_count = 0

        while env.winner == 0:
            moves_count += 1
            # QAgent's turn
            if (white_player == "q" and env.player == 1) or \
                    (black_player == "q" and env.player == -1):

                valid_actions = get_valid_actions(env)

                q_action = q_agent.choose_action(valid_actions)

                if env.player == -1:
                    q_action = env.recode_coordinates(q_action)

                env.move(q_action)

                local_reward = calculate_move_reward(env, q_action, local_reward)

            # Opponent's turn
            elif (white_player == "mcts" and env.player == 1) or \
                    (black_player == "mcts" and env.player == -1):

                if env.player == -1:
                    valid_actions = [env.recode_coordinates(i) for i in env.get_action_space()]
                else:
                    valid_actions = env.get_action_space()

                action = opponent.choose_action(valid_actions)

                if env.player == -1:
                    action = env.recode_coordinates(action)

                env.move(action)
                local_reward = move_count_punishment(moves_count, 25, local_reward)

                if q_action is not None and local_reward != 0:
                    q_agent.update(q_action, local_reward, env.get_action_space())

        if ("q" == white_player and env.winner == 1) or \
                ("q" == black_player and env.winner == -1):
            reward = 1
        else:
            reward = -1

        q_agent.update(q_action, reward, env.get_action_space())

        if (episode + 1) % 10 == 0:
            q_agent.action_selector.decay_epsilon(decay_factor)

        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1} completed")

        # if (episode + 1) % 200 == 0:
        #    opponent = deepcopy(q_agent)

    return q_agent


def test_q_agent(q_agent, games):
    env = HexPosition()
    wins = 0
    mcts = MCTS(env, n_simulations=10, exploration_weight=0.1,  max_iterations=100)

    def agent(_, values):
        return q_agent.choose_action(values)

    white_player = "mcts"
    black_player = "q"

    for game in range(games):
        q_win = False
        white_player, black_player = switch_players(game, white_player, black_player)

        env.reset()
        mcts.update_root(env)

        while env.winner == 0:
            if (white_player == "q" and env.player == 1) or \
                    (black_player == "q" and env.player == -1):
                valid_actions = get_valid_actions(env)

                action = q_agent.choose_action(valid_actions)

                if env.player == -1:
                    action = env.recode_coordinates(action)

                env.move(action)

            # Opponent's turn
            elif (white_player == "mcts" and env.player == 1) or \
                    (black_player == "mcts" and env.player == -1):
                env.move(mcts.run(timeout=0.2, agent=agent))

        if (white_player == "q" and env.winner == 1) or \
                (black_player == "q" and env.winner == -1):
            q_win = True
            wins += 1

        if q_win:
            if env.winner == 1:
                print("Q won as white!")
            else:
                print("Q won as black!")
        else:
            print("Q failed!")

    win_rate = wins / games
    print(f"Win rate: {win_rate * 100}%")


def get_valid_actions(env):
    if env.player == -1:
        return [env.recode_coordinates(i) for i in env.get_action_space()]
    else:
        return env.get_action_space()


def plot_losses(losses, name, plot_statistics):
    plt.plot(losses)
    plt.title(f"Loss over time ({name.replace('_', ' ')})")
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    if plot_statistics:
        plt.show()
    else:
        plt.savefig(f"plots/{name}_{datetime.datetime.now().strftime('%Y%m%d%H%M')}.png")


if __name__ == '__main__':
    board_size = 7
    learning_rate = 0.1
    gamma = 0.99
    epsilon = 0.9
    decay_factor = 0.999
    episodes = 10000
    test_games = 10
    hidden_size = 128

    q_agent_file = Path("q_agent.pt")

    q_agent = QAgent(board_size=board_size, lr=learning_rate, gamma=gamma, selector=EpsilonGreedySelector(epsilon))

    if q_agent_file.is_file():
        print(f"Q-Agent model loading...")
        q_agent.load(q_agent_file)

    a2c_agent = A2CAgent(board_size, learning_rate, gamma, hidden_size)
    train_a2c_agent(a2c_agent, q_agent, 1000)
    plot_losses(a2c_agent.losses, "A2C Agent", True)

    def test_agent(state, values):
        return a2c_agent.choose_action(state, values)

    env = HexPosition()
    env.human_vs_machine(human_player=-1, machine=test_agent)

    exit(0)

    q_agent = train_stage(q_agent, 4, 5000, decay_factor, "Beginner")
    plot_losses(q_agent.losses, "Q Agent Stage 1", True)

    q_agent.action_selector.epsilon = epsilon
    q_agent = train_stage(q_agent, 5, 8000, decay_factor, "Beginner")
    plot_losses(q_agent.losses, "Q Agent Stage 2", True)

    q_agent.action_selector.epsilon = epsilon
    q_agent = train_stage(q_agent, 6, 1400, decay_factor, "Average")
    plot_losses(q_agent.losses, "Q Agent Stage 3", True)

    q_agent.action_selector.epsilon = epsilon
    q_agent = train_stage(q_agent, 7, 6500, decay_factor, "Good")
    plot_losses(q_agent.losses, "Q Agent Stage 4", True)

    q_agent.action_selector.epsilon = epsilon
    q_agent = train_stage(q_agent, 7, 10000, decay_factor, "Strong")
    plot_losses(q_agent.losses, "Q Agent Stage 5", True)

    # q_agent.action_selector.epsilon = epsilon
    # q_agent = train_q_agent(q_agent, 600, decay_factor)
    # plot_losses(q_agent.losses, "Q Agent Final", True)

    test_q_agent(q_agent, test_games)

    print(f"Saving agent...")
    q_agent.save(q_agent_file)

    env = HexPosition()

    def agent(_, values):
        if len(values) % 2 == 0:
            return env.recode_coordinates(q_agent.choose_action([env.recode_coordinates(i) for i in values]))
        else:
            return q_agent.choose_action(values)

    env.human_vs_machine(human_player=1, machine=agent)
