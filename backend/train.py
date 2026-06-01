from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .environment import MazeEnvironment
    from .q_learning_agent import train_q_learning
except ImportError:  # pragma: no cover - allows direct execution
    from environment import MazeEnvironment
    from q_learning_agent import train_q_learning


BASE_DIR = Path(__file__).resolve().parent
Q_TABLE_PATH = BASE_DIR / "model" / "q_table.npy"
TRAINING_GRAPH_PATH = BASE_DIR / "static" / "training_rewards.png"


def train(episodes: int = 2500) -> dict:
    env = MazeEnvironment(grid_size=8, n_walls=13, n_traps=6, max_steps=200, seed=42)
    _agent, _history, summary = train_q_learning(
        env,
        episodes=episodes,
        q_table_path=Q_TABLE_PATH,
        graph_path=TRAINING_GRAPH_PATH,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Q-Learning maze agent.")
    parser.add_argument("--episodes", type=int, default=2500, help="Number of training episodes.")
    args = parser.parse_args()

    summary = train(episodes=args.episodes)
    print("Training completed.")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"Saved Q-table: {Q_TABLE_PATH}")
    print(f"Saved training graph: {TRAINING_GRAPH_PATH}")


if __name__ == "__main__":
    main()
