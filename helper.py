import datetime
from random import choice
from copy import deepcopy

import matplotlib.pyplot as plt

from hex_engine import HexPosition
from evaluation import calc_local_reward


def switch_players(current_count, white_player, black_player):
    if current_count % 3 == 0:
        return black_player, white_player

    return white_player, black_player


def train_stage(agent, size, episodes, decay_factor, reward_stage, agent_type="q"):
    env = HexPosition(size=size)

    white_player = "agent"
    black_player = "random"

    for episode in range(episodes):
        white_player, black_player = switch_players(episode, white_player, black_player)

        env.reset()
        action = None
        state = None
        next_state = None
        local_reward = 0
        move_count = 0

        while env.winner == 0:
            if move_count > 22:
                break

            if env.player == 1:
                current_state = deepcopy(env.board)
                action_space = env.get_action_space()
            else:
                current_state = env.recode_black_as_white()
                action_space = env.get_action_space(True)

            move_count += 1
            if (white_player == "agent" and env.player == 1) or \
                    (black_player == "agent" and env.player == -1):
                next_state = None
                state = deepcopy(current_state)

                if agent_type == "q":
                    action = agent.choose_action(action_space)
                elif agent_type == "a2c":
                    action = agent.choose_action(current_state, action_space)

                if black_player == "agent":
                    action = env.recode_coordinates(action)

                env.move(action)

                local_reward = calc_local_reward(reward_stage, env.board, action)
            elif (white_player == "random" and env.player == 1) or \
                 (black_player == "random" and env.player == -1):
                env.move(choice(env.get_action_space()))

                if black_player == "agent":
                    next_state = env.recode_black_as_white()
                else:
                    next_state = deepcopy(env.board)

                if action is not None and env.winner == 0 and local_reward != 0:
                    if black_player == "agent":
                        action = env.recode_coordinates(action)
                        action_space = env.get_action_space(True)

                    if agent_type == "q":
                        agent.update(action, local_reward, action_space)
                    elif agent_type == "a2c" and state is not None and next_state is not None:
                        agent.train_step(state, action, local_reward, next_state, 0)

        if black_player == "agent":
            action = env.recode_coordinates(action)
            action_space = env.get_action_space(True)
            if next_state is None:
                next_state = env.recode_black_as_white()
        else:
            action_space = env.get_action_space()

        if next_state is None and white_player == "agent":
            next_state = deepcopy(env.board)

        if ("agent" == white_player and env.winner == 1) or \
                ("agent" == black_player and env.winner == -1):
            reward = 1
        else:
            reward = -1

        if agent_type == "q":
            agent.update(action, reward, action_space)
            agent.decay_epsilon(decay_factor)
        elif agent_type == "a2c":
            agent.train_step(state, action, reward, next_state, 1)

        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1} completed | Current loss {agent.losses[-1]}")

    return agent


def plot_losses(losses, name, plot_statistics):
    plt.plot(losses)
    plt.title(f"Loss over time ({name})")
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    if plot_statistics:
        plt.show()
    else:
        plt.savefig(f"{name.replace(' ', '_')}_{datetime.datetime.now().strftime('%Y%m%d%H%M')}.png")
