from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from .environment import MazeEnvironment
except ImportError:  # pragma: no cover - allows running as a script
    from environment import MazeEnvironment


class QLearningAgent:
    """Tabular Q-Learning agent for the maze."""

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        seed: int | None = 42,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((n_states, n_actions), dtype=float)

    def choose_action(self, state_id: int, explore: bool = True) -> int:
        """Choose an action using epsilon-greedy exploration."""

        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.best_action(state_id)

    def best_action(self, state_id: int) -> int:
        """Return the greedy policy action for a state."""

        return int(np.argmax(self.q_table[state_id]))

    def update(
        self,
        state_id: int,
        action: int,
        reward: float,
        next_state_id: int,
        done: bool,
    ) -> None:
        future_value = 0.0 if done else float(np.max(self.q_table[next_state_id]))
        target = reward + self.gamma * future_value
        old_value = self.q_table[state_id, action]
        self.q_table[state_id, action] = old_value + self.alpha * (target - old_value)

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.q_table)

    def load(self, path: str | Path) -> None:
        loaded = np.load(path)
        expected_shape = (self.n_states, self.n_actions)
        if loaded.shape != expected_shape:
            raise ValueError(f"Q-table shape {loaded.shape} does not match {expected_shape}.")
        self.q_table = loaded.astype(float)


def moving_average(values: list[float], window: int = 50) -> list[float]:
    return [
        float(np.mean(values[max(0, index - window + 1) : index + 1]))
        for index in range(len(values))
    ]


def train_q_learning(
    env: MazeEnvironment,
    episodes: int = 2500,
    alpha: float = 0.1,
    gamma: float = 0.95,
    epsilon: float = 1.0,
    epsilon_min: float = 0.01,
    epsilon_decay: float = 0.995,
    seed: int | None = 42,
    q_table_path: str | Path | None = None,
    graph_path: str | Path | None = None,
) -> tuple[QLearningAgent, dict[str, list[float]], dict[str, Any]]:
    """Train Q-Learning on the maze and optionally save outputs."""

    agent = QLearningAgent(
        env.n_states(),
        env.n_actions(),
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
        seed=seed,
    )
    history: dict[str, list[float]] = {
        "reward": [],
        "steps": [],
        "success": [],
        "epsilon": [],
    }

    for _episode in range(1, episodes + 1):
        position = env.start
        visited = {env.start}
        steps = 0
        total_reward = 0.0
        reached_goal = False
        state_id = env.state_id(position)

        for _ in range(env.max_steps):
            action = agent.choose_action(state_id, explore=True)
            result = env.move(position, action, visited, steps)
            next_state_id = env.state_id(result.position)

            agent.update(state_id, action, result.reward, next_state_id, result.done)

            position = result.position
            visited.add(position)
            steps = result.steps
            state_id = next_state_id
            total_reward += result.reward

            if result.done:
                reached_goal = result.reached_goal
                break

        agent.decay_epsilon()
        history["reward"].append(float(total_reward))
        history["steps"].append(float(steps))
        history["success"].append(float(1 if reached_goal else 0))
        history["epsilon"].append(float(agent.epsilon))

    if q_table_path is not None:
        agent.save(q_table_path)
    if graph_path is not None:
        plot_training_rewards(history, graph_path)

    policy_run = run_greedy_policy(env, agent)
    final_window = history["success"][-min(200, len(history["success"])) :]
    summary = {
        "episodes": episodes,
        "final_success_rate": round(float(np.mean(final_window) * 100), 2) if final_window else 0.0,
        "final_epsilon": round(float(agent.epsilon), 4),
        "best_path_length": len(policy_run["path"]) - 1,
        "best_path_reward": policy_run["total_reward"],
        "goal_reached_by_policy": policy_run["reached_goal"],
    }
    return agent, history, summary


def run_greedy_policy(env: MazeEnvironment, agent: QLearningAgent) -> dict[str, Any]:
    """Run the learned greedy policy from start to goal."""

    position = env.start
    visited = {env.start}
    steps = 0
    state_id = env.state_id(position)
    path = [position]
    actions: list[str] = []
    rewards = [0]
    total_reward = 0
    reached_goal = False

    for _ in range(env.max_steps):
        action = agent.best_action(state_id)
        result = env.move(position, action, visited, steps)
        position = result.position
        visited.add(position)
        steps = result.steps
        state_id = env.state_id(position)
        total_reward += result.reward
        path.append(position)
        actions.append(result.action)
        rewards.append(total_reward)

        if result.done:
            reached_goal = result.reached_goal
            break

    return {
        "path": [list(item) for item in path],
        "actions": actions,
        "cumulative_rewards": rewards,
        "total_reward": total_reward,
        "reached_goal": reached_goal,
    }


def plot_training_rewards(history: dict[str, list[float]], output_path: str | Path) -> None:
    """Save reward-vs-episode graph for the web app/report."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rewards = history["reward"]
    episodes = list(range(1, len(rewards) + 1))

    plt.figure(figsize=(10, 5.5))
    plt.plot(episodes, rewards, alpha=0.25, label="Episode reward", color="#2f6fed")
    plt.plot(
        episodes,
        moving_average(rewards, 50),
        linewidth=2.4,
        label="50-episode moving average",
        color="#f28c28",
    )
    plt.title("Q-Learning Training Reward vs Episode")
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()
