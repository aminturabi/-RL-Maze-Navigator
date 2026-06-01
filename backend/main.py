from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

try:
    from .environment import MazeEnvironment, StepResult
    from .q_learning_agent import QLearningAgent, train_q_learning
except ImportError:  # pragma: no cover - allows uvicorn main:app from backend/
    from environment import MazeEnvironment, StepResult
    from q_learning_agent import QLearningAgent, train_q_learning


BASE_DIR = Path(__file__).resolve().parent
Q_TABLE_PATH = BASE_DIR / "model" / "q_table.npy"
TRAINING_GRAPH_PATH = BASE_DIR / "static" / "training_rewards.png"
MAZE_CONFIG = {
    "grid_size": 8,
    "n_walls": 13,
    "n_traps": 6,
    "max_steps": 200,
}


class MoveRequest(BaseModel):
    action: str = Field(..., examples=["UP"])


class TrainRequest(BaseModel):
    episodes: int = Field(default=2500, ge=1, le=20000)


@dataclass
class PlayerState:
    position: tuple[int, int]
    visited: set[tuple[int, int]] = field(default_factory=set)
    path: list[tuple[int, int]] = field(default_factory=list)
    score: int = 0
    steps: int = 0
    reward_total: int = 0
    penalty_total: int = 0
    wall_hits: int = 0
    trap_hits: int = 0
    last_reward: int = 0
    last_action: str | None = None
    done: bool = False


app = FastAPI(
    title="Human vs AI RL Maze Navigator",
    description="FastAPI backend for a Q-Learning maze game.",
    version="1.0.0",
)

DEFAULT_ALLOWED_ORIGINS = (
    "http://localhost:5173,"
    "http://127.0.0.1:5173,"
    "http://localhost:3000,"
    "http://127.0.0.1:3000"
)
allowed_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

def create_environment(seed: int | None = None) -> MazeEnvironment:
    return MazeEnvironment(**MAZE_CONFIG, seed=seed)


env = create_environment(seed=42)
agent = QLearningAgent(env.n_states(), env.n_actions())
training_summary: dict[str, Any] | None = None
trained = False


def load_saved_q_table() -> None:
    global trained
    if Q_TABLE_PATH.exists():
        agent.load(Q_TABLE_PATH)
        trained = True


def new_player() -> PlayerState:
    return PlayerState(position=env.start, visited={env.start}, path=[env.start])


def new_game_state(message: str = "Game ready. Press Start Game to begin.") -> dict[str, Any]:
    return {
        "human": new_player(),
        "ai": new_player(),
        "winner": None,
        "game_over": False,
        "status_message": message,
    }


game_state = new_game_state()
load_saved_q_table()
if trained:
    game_state["status_message"] = "Saved Q-table loaded. Start the game when ready."


def position_to_list(position: tuple[int, int]) -> list[int]:
    return [int(position[0]), int(position[1])]


def serialize_player(player: PlayerState) -> dict[str, Any]:
    return {
        "position": position_to_list(player.position),
        "path": [position_to_list(item) for item in player.path],
        "score": player.score,
        "steps": player.steps,
        "reward_total": player.reward_total,
        "penalty_total": player.penalty_total,
        "wall_hits": player.wall_hits,
        "trap_hits": player.trap_hits,
        "last_reward": player.last_reward,
        "last_action": player.last_action,
        "done": player.done,
    }


def serialize_state() -> dict[str, Any]:
    data = env.to_dict()
    data.update(
        {
            "human": serialize_player(game_state["human"]),
            "ai": serialize_player(game_state["ai"]),
            "winner": game_state["winner"],
            "game_over": game_state["game_over"],
            "status_message": game_state["status_message"],
            "trained": trained,
            "training_summary": training_summary,
            "training_graph_available": TRAINING_GRAPH_PATH.exists(),
            "training_graph_url": "/training-graph" if TRAINING_GRAPH_PATH.exists() else None,
        }
    )
    return data


def apply_result(player: PlayerState, result: StepResult) -> None:
    player.position = result.position
    player.steps = result.steps
    player.score += result.reward
    player.last_reward = result.reward
    player.last_action = result.action
    player.path.append(result.position)

    if result.valid:
        player.visited.add(result.position)
    if result.reward > 0:
        player.reward_total += result.reward
    elif result.reward < 0:
        player.penalty_total += result.reward
    if result.hit_wall:
        player.wall_hits += 1
    if result.hit_trap:
        player.trap_hits += 1
    if result.done:
        player.done = True


def finish_turn(player_name: str, result: StepResult) -> None:
    player_label = "Human" if player_name == "human" else "AI"
    if result.reached_goal:
        game_state["winner"] = player_label
        game_state["game_over"] = True
        game_state["status_message"] = f"{player_label} won"
        return

    if player_name == "ai" and result.hit_trap:
        game_state["ai"].done = True
        game_state["status_message"] = "AI hit a trap and stopped"
        if game_state["human"].done:
            game_state["game_over"] = True
        return

    if result.done:
        game_state["status_message"] = f"{player_label} reached maximum steps"
    else:
        game_state["status_message"] = f"{player_label}: {result.reason}"

    human_done = game_state["human"].done
    ai_done = game_state["ai"].done
    if human_done and ai_done and game_state["winner"] is None:
        game_state["game_over"] = True
        game_state["status_message"] = "Game over: maximum steps reached"


def ensure_game_can_continue(player: PlayerState, player_label: str) -> None:
    if game_state["game_over"]:
        raise HTTPException(status_code=409, detail=f"Game already finished. Winner: {game_state['winner']}.")
    if player.done:
        raise HTTPException(status_code=409, detail=f"{player_label} has already finished.")


def path_action_for(position: tuple[int, int]) -> int | None:
    """Choose the next action from a safe path in the current random maze."""

    path = env.shortest_path(position, avoid_traps=True)
    if len(path) < 2:
        path = env.shortest_path(position, avoid_traps=False)
    if len(path) < 2:
        return None
    return env.action_between(path[0], path[1])


def choose_ai_action(ai: PlayerState) -> int:
    """Use the trained Q-table when it fits the current maze, otherwise pathfind."""

    path_action = path_action_for(ai.position)
    state_id = env.state_id(ai.position)
    q_action = agent.best_action(state_id)
    q_values = agent.q_table[state_id]

    if trained and q_values.any():
        q_result = env.move(ai.position, q_action, ai.visited, ai.steps)
        q_move_is_safe = q_result.valid and not q_result.hit_trap and not q_result.revisited
        if q_move_is_safe and (path_action is None or q_action == path_action):
            return q_action

    if path_action is not None:
        return path_action
    return q_action


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "message": "Backend is running"}


@app.get("/state")
def get_state() -> dict[str, Any]:
    return serialize_state()


@app.post("/reset")
def reset_game() -> dict[str, Any]:
    global env, game_state
    env = create_environment(seed=None)
    game_state = new_game_state("New random maze generated. Human and AI are at the start.")
    return serialize_state()


@app.post("/move-human")
def move_human(payload: MoveRequest) -> dict[str, Any]:
    human = game_state["human"]
    ensure_game_can_continue(human, "Human")
    try:
        result = env.move(human.position, payload.action, human.visited, human.steps)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    apply_result(human, result)
    finish_turn("human", result)
    return serialize_state()


@app.post("/move-ai")
def move_ai() -> dict[str, Any]:
    ai = game_state["ai"]
    ensure_game_can_continue(ai, "AI")

    action = choose_ai_action(ai)
    result = env.move(ai.position, action, ai.visited, ai.steps)

    apply_result(ai, result)
    finish_turn("ai", result)
    if not trained and not game_state["game_over"]:
        game_state["status_message"] = "AI used an untrained Q-table. Click Train AI for a better policy."
    return serialize_state()


@app.post("/train")
def train_ai(payload: TrainRequest) -> dict[str, Any]:
    global agent, trained, training_summary

    agent, _history, training_summary = train_q_learning(
        env,
        episodes=payload.episodes,
        q_table_path=Q_TABLE_PATH,
        graph_path=TRAINING_GRAPH_PATH,
    )
    trained = True
    game_state["status_message"] = (
        f"AI training completed for {payload.episodes} episodes. "
        f"Success rate: {training_summary['final_success_rate']}%."
    )
    return serialize_state()


@app.get("/training-graph")
def training_graph() -> FileResponse:
    if not TRAINING_GRAPH_PATH.exists():
        raise HTTPException(status_code=404, detail="Training graph not found. Train the AI first.")
    return FileResponse(TRAINING_GRAPH_PATH, media_type="image/png", filename="training_rewards.png")


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Human vs AI RL Maze Navigator backend",
        "docs": "/docs",
        "state": "/state",
    }
