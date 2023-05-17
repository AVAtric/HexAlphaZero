import datetime
import configparser
from random import choice
from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.utils.data

from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi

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

    wins, losses = 0, 0

    for episode in range(episodes):
        white_player, black_player = switch_players(episode, white_player, black_player)

        env.reset()
        action = None
        state = None
        next_state = None
        local_reward = 0
        move_count = 0

        while env.winner == 0:
            if move_count > 24:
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
                    action = agent.choose_action(current_state, action_space, episode)

                if black_player == "agent":
                    action = env.recode_coordinates(action)

                env.move(action)

                if move_count > 17:
                    local_reward = -0.1
                else:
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
            wins += 1
        else:
            reward = -1
            losses += 1

        if agent_type == "q":
            agent.update(action, reward, action_space)
            agent.decay_epsilon(decay_factor)
        elif agent_type == "a2c":
            agent.train_step(state, action, reward, next_state, 1)

        if (episode + 1) % 100 == 0:
            win_rate = (wins / 100) * 100
            loss_rate = (losses / 100) * 100
            print(f"Episode {episode + 1} completed | Current loss {agent.losses[-1]} | "
                  f"Win rate: {win_rate}% | Loss rate: {loss_rate}%")
            wins, losses = 0, 0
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


def db_connect(conf):
    uri = f"mongodb+srv://{conf['username']}:{conf['password']}@{conf['host']}/?retryWrites=true&w=majority"

    # Create a new client and connect to the server
    client = MongoClient(uri, server_api=ServerApi('1'))

    # Send a ping to confirm a successful connection
    try:
        client.admin.command('ping')
        print(f"Pinged your deployment. You successfully connected to MongoDB!")
    except Exception as e:
        print(e)
        exit(1)

    return client


def read_config():
    data = {}
    config = configparser.ConfigParser()
    config.read('config.ini')
    for section in config.sections():
        for key in config[section]:
            if key == 'debug':
                if config[section][key] == 'True':
                    data[key] = True
                else:
                    data[key] = False
            else:
                data[key] = config[section][key]

    return data


def get_replays(gameplays_db):
    replays = gameplays_db.find({})
    return list(replays)


def preprocess_data(replays):
    boards = []
    policies = []
    values = []

    for replay in replays:
        gameplay = replay['gameplay']
        moves = replay['moves']
        winner = replay['winner']

        hex_position = HexPosition(size=len(gameplay[0]))

        for idx, move in enumerate(moves):
            board = np.array(gameplay[idx + 1], dtype=np.float32).flatten()
            action = hex_position.coordinate_to_scalar(move)
            policy = np.zeros(hex_position.size * hex_position.size, dtype=np.float32)
            policy[action] = 1.0
            value = winner * hex_position.player

            boards.append(board)
            policies.append(policy)
            values.append(value)

            hex_position.move(move)

    boards = torch.tensor(np.stack(boards), dtype=torch.float32)
    policies = torch.tensor(np.stack(policies), dtype=torch.float32)
    values = torch.tensor(values).unsqueeze(1)

    return boards, policies, values


def train_hex_model(model, data, epochs=100, batch_size=32, learning_rate=1e-3):
    boards, policies, values = data

    # Convert values tensor to float32
    values = values.clone().detach().to(torch.float32)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    policy_loss_fn = nn.BCEWithLogitsLoss()
    value_loss_fn = nn.MSELoss()

    dataset = torch.utils.data.TensorDataset(boards, policies, values)
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    loss = None

    for epoch in range(epochs):
        for batch in data_loader:
            board, policy_target, value_target = batch
            optimizer.zero_grad()

            policy_pred, value_pred = model(board)

            policy_loss = policy_loss_fn(policy_pred, policy_target)
            value_loss = value_loss_fn(value_pred, value_target)
            loss = policy_loss + value_loss

            loss.backward()
            optimizer.step()

        if loss is not None:
            print(f"Epoch {epoch + 1}/{epochs} - Loss: {loss.item()}")
