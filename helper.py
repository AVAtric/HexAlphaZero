import random
from copy import deepcopy
from hex_engine import HexPosition
from evaluation import calc_local_reward


def get_valid_actions(env):
    if env.player == -1:
        return [env.recode_coordinates(i) for i in env.get_action_space()]
    else:
        return env.get_action_space()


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
            move_count += 1
            if (white_player == "agent" and env.player == 1) or \
                    (black_player == "agent" and env.player == -1):
                next_state = None

                if env.player == 1:
                    state = deepcopy(env.board)
                else:
                    state = env.recode_black_as_white()

                valid_actions = get_valid_actions(env)

                if agent_type == "q":
                    action = agent.choose_action(valid_actions)
                elif agent_type == "a2c":
                    action = agent.choose_action(state, valid_actions)

                if env.player == -1:
                    action = env.recode_coordinates(action)

                env.move(action)

                local_reward = calc_local_reward(reward_stage, env.board, action, move_count)
            elif (white_player == "random" and env.player == 1) or \
                 (black_player == "random" and env.player == -1):
                env.move(random.choice(env.get_action_space()))

                if env.player == 1:
                    next_state = env.recode_black_as_white()
                else:
                    next_state = deepcopy(env.board)

                if action is not None and env.winner != 0:
                    if agent_type == "q":
                        agent.update(action, local_reward, env.get_action_space())
                    elif agent_type == "a2c" and state is not None and next_state is not None:
                        agent.train_step(state, action, local_reward, next_state, 0)

        if next_state is None:
            next_state = deepcopy(env.board)

        if ("agent" == white_player and env.winner == 1) or \
                ("agent" == black_player and env.winner == -1):
            reward = 1
        else:
            reward = -1

        if agent_type == "q":
            agent.update(action, reward, env.get_action_space())
            agent.action_selector.decay_epsilon(decay_factor)
        elif agent_type == "a2c":
            agent.train_step(state, action, reward, next_state, 1)

        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1} completed")

    return agent
