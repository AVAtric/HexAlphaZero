import datetime
import configparser

from random import choice
from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.utils.data

from torch.optim.lr_scheduler import ReduceLROnPlateau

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
            win_rate = (wins / (episode + 1)) * 100
            loss_rate = (losses / (episode + 1)) * 100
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


def db_connect(conf, train=True):
    if train:
        uri = f"mongodb+srv://{conf['username']}:{conf['password']}@{conf['train_host']}/?retryWrites=true&w=majority"
    else:
        uri = f"mongodb+srv://{conf['username']}:{conf['password']}@{conf['val_host']}/?retryWrites=true&w=majority"

    # Create a new client and connect to the server
    client = MongoClient(uri, server_api=ServerApi('1'))

    # Send a ping to confirm a successful connection
    try:
        client.admin.command('ping')
        deployment = "training" if train else "validate"
        print(f"Pinged your {deployment} deployment.")
    except Exception as e:
        print(e)
        exit(1)

    return client


def select_database(conf, train=True):
    client = db_connect(conf, train)
    db = client['gameplay_db']
    return db['gameplays']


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
            if idx % 2 != 0:
                hex_position.board = gameplay[idx]
                board = np.array(hex_position.recode_black_as_white(), dtype=np.float32)
                move = hex_position.recode_coordinates(move)
            else:
                board = np.array(gameplay[idx], dtype=np.float32)

            policy = hex_position.coordinate_to_scalar(move)
            action = np.zeros(hex_position.size * hex_position.size, dtype=np.float32)

            if idx % 2 != 0 and winner == -1:
                action[policy] = 1
            if idx % 2 == 0 and winner == 1:
                action[policy] = 1
            else:
                action[policy] = -1

            boards.append(board)
            policies.append(action)
            values.append(action[policy])

    boards = torch.tensor(np.stack(boards), dtype=torch.float32)
    policies = torch.tensor(np.stack(policies), dtype=torch.float32)
    values = torch.tensor(values).unsqueeze(1)

    return boards, policies, values


def train_hex_model(model, train_data, val_data, epochs=100, batch_size=32, learning_rate=1e-3, weight_decay=1e-4,
                    patience=50, lr_reduction_factor=0.5):
    boards_train, policies_train, values_train = train_data
    boards_val, policies_val, values_val = val_data

    # Convert values tensors to float32
    values_train = values_train.clone().detach()
    values_val = values_val.clone().detach()

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, 'min', patience=5, factor=lr_reduction_factor, verbose=True)

    policy_loss_fn = nn.CrossEntropyLoss()
    value_loss_fn = nn.MSELoss()

    train_dataset = torch.utils.data.TensorDataset(boards_train, policies_train, values_train)
    train_data_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_dataset = torch.utils.data.TensorDataset(boards_val, policies_val, values_val)
    val_data_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=True)

    best_val_loss = float('inf')
    epochs_since_best = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch in train_data_loader:
            board, policy_target, value_target = batch
            optimizer.zero_grad()

            policy_pred, value_pred = model(board)

            policy_loss = policy_loss_fn(policy_pred, policy_target)
            value_loss = value_loss_fn(value_pred, value_target)
            loss = policy_loss + value_loss

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_data_loader)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for val_batch in val_data_loader:
                val_board, val_policy_target, val_value_target = val_batch
                val_policy_pred, val_value_pred = model(val_board)
                val_policy_loss = policy_loss_fn(val_policy_pred, val_policy_target)
                val_value_loss = value_loss_fn(val_value_pred, val_value_target)
                val_loss += val_policy_loss.item() + val_value_loss.item()

        scheduler.step(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_since_best = 0
        else:
            epochs_since_best += 1
            if epochs_since_best >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        val_loss /= len(val_data_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Save the model with the best validation loss
            torch.save(model.state_dict(), 'best_model.pt')

        print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

    return model

