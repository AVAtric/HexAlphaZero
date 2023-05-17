from pathlib import Path

from copy import deepcopy

from q_agent import QAgent, EpsilonGreedySelector
from hex_engine import HexPosition
from a2c_agent import A2CAgent, train_a2c_agent
from helper import train_stage, plot_losses, read_config, db_connect, \
    get_replays, preprocess_data, train_hex_model
from mcts import HexModel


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


if __name__ == '__main__':
    conf = read_config()
    client = db_connect(conf)

    db = client['gameplay_db']

    gameplays_db = db['gameplays']

    replays = get_replays(gameplays_db)
    data = preprocess_data(replays)

    board_size = len(replays[0]['gameplay'][0])
    model = HexModel(board_size)
    train_hex_model(model, data)
    exit()

    board_size = int(conf['size'])
    learning_rate = 0.1
    gamma = 0.99
    epsilon = 0.9
    decay_factor = 0.999
    hidden_size = 128
    lambd = 0.8
    episodes = 1000

    q_agent_file = Path("q_agent.pt")
    a2c_agent_actor_file = Path("actor-a2c_agent.pt")
    a2c_agent_critic_file = Path("critic-a2c_agent.pt")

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
