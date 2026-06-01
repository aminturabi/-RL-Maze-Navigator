from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class StepResult:
    """Result returned after moving one player in the maze."""

    old_position: tuple[int, int]
    position: tuple[int, int]
    steps: int
    reward: int
    done: bool
    valid: bool
    reason: str
    action: str
    cell_type: int
    reached_goal: bool = False
    hit_wall: bool = False
    hit_trap: bool = False
    revisited: bool = False


class MazeEnvironment:
    """8x8 reinforcement learning maze environment.

    This module is adapted from the original notebook implementation, but the
    movement function is stateless so the same maze can be shared by the human
    player, the AI player, and the training loop.
    """

    ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")
    ACTION_MAP = {
        0: (-1, 0),
        1: (1, 0),
        2: (0, -1),
        3: (0, 1),
    }
    ACTION_INDEX = {name: index for index, name in enumerate(ACTIONS)}
    KEY_ACTIONS = {
        "ARROWUP": "UP",
        "ARROWDOWN": "DOWN",
        "ARROWLEFT": "LEFT",
        "ARROWRIGHT": "RIGHT",
    }

    EMPTY = 0
    WALL = 1
    TRAP = 2
    GOAL = 3
    START = 4

    REWARD_STEP = -1
    REWARD_GOAL = 500
    REWARD_TRAP = -100
    REWARD_WALL = -50
    REWARD_REVISIT = -2

    def __init__(
        self,
        grid_size: int = 8,
        n_walls: int = 13,
        n_traps: int = 6,
        max_steps: int = 200,
        seed: int | None = 42,
        grid: Iterable[Iterable[int]] | None = None,
    ) -> None:
        if grid_size not in (7, 8):
            raise ValueError("Project requires a 7x7 or 8x8 grid.")

        self.grid_size = grid_size
        self.n_walls = n_walls
        self.n_traps = n_traps
        self.max_steps = max_steps
        self.seed = seed
        self.rng = random.Random(seed)
        self.start = (grid_size - 1, 0)
        self.goal = (0, grid_size - 1)

        if grid is None:
            self.grid = self._generate_valid_maze()
        else:
            self.grid = np.array(grid, dtype=int)
            if self.grid.shape != (grid_size, grid_size):
                raise ValueError("Provided grid shape does not match grid_size.")

    def _has_path(self, blocked: set[tuple[int, int]]) -> bool:
        """Check that at least one route from start to goal exists."""

        queue: deque[tuple[int, int]] = deque([self.start])
        seen = {self.start}

        while queue:
            row, col = queue.popleft()
            if (row, col) == self.goal:
                return True

            for d_row, d_col in self.ACTION_MAP.values():
                next_row, next_col = row + d_row, col + d_col
                next_pos = (next_row, next_col)
                if not self.in_bounds(next_pos):
                    continue
                if next_pos in blocked or next_pos in seen:
                    continue
                seen.add(next_pos)
                queue.append(next_pos)

        return False

    def _generate_valid_maze(self) -> np.ndarray:
        """Generate random walls and traps while keeping the maze solvable."""

        cells = [
            (row, col)
            for row in range(self.grid_size)
            for col in range(self.grid_size)
            if (row, col) not in (self.start, self.goal)
        ]

        for _ in range(1000):
            shuffled = cells.copy()
            self.rng.shuffle(shuffled)
            walls = set(shuffled[: self.n_walls])
            if not self._has_path(walls):
                continue

            remaining = [cell for cell in shuffled[self.n_walls :] if cell not in walls]
            traps = set(remaining[: self.n_traps])
            if not self._has_path(walls | traps):
                continue
            break
        else:
            raise RuntimeError("Could not generate a valid maze. Try fewer walls.")

        grid = np.zeros((self.grid_size, self.grid_size), dtype=int)
        for row, col in walls:
            grid[row, col] = self.WALL
        for row, col in traps:
            grid[row, col] = self.TRAP

        grid[self.goal] = self.GOAL
        grid[self.start] = self.START
        return grid

    def in_bounds(self, position: tuple[int, int]) -> bool:
        row, col = position
        return 0 <= row < self.grid_size and 0 <= col < self.grid_size

    def state_id(self, position: tuple[int, int]) -> int:
        return position[0] * self.grid_size + position[1]

    def n_states(self) -> int:
        return self.grid_size * self.grid_size

    def n_actions(self) -> int:
        return len(self.ACTIONS)

    def normalize_action(self, action: str | int) -> int:
        if isinstance(action, int):
            if action in self.ACTION_MAP:
                return action
            raise ValueError(f"Action index must be between 0 and {self.n_actions() - 1}.")

        normalized = str(action).strip().upper()
        normalized = self.KEY_ACTIONS.get(normalized, normalized)
        if normalized not in self.ACTION_INDEX:
            allowed = ", ".join(self.ACTIONS)
            raise ValueError(f"Invalid action '{action}'. Allowed actions: {allowed}.")
        return self.ACTION_INDEX[normalized]

    def cell_name(self, cell_value: int) -> str:
        names = {
            self.EMPTY: "empty",
            self.WALL: "wall",
            self.TRAP: "trap",
            self.GOAL: "goal",
            self.START: "start",
        }
        return names.get(int(cell_value), "unknown")

    def move(
        self,
        position: tuple[int, int],
        action: str | int,
        visited: set[tuple[int, int]],
        steps: int,
    ) -> StepResult:
        """Move a player one step and calculate the reward/penalty."""

        action_index = self.normalize_action(action)
        action_name = self.ACTIONS[action_index]
        row, col = position
        d_row, d_col = self.ACTION_MAP[action_index]
        next_position = (row + d_row, col + d_col)
        next_steps = steps + 1

        if not self.in_bounds(next_position):
            return StepResult(
                old_position=position,
                position=position,
                steps=next_steps,
                reward=self.REWARD_WALL,
                done=next_steps >= self.max_steps,
                valid=False,
                reason="Invalid move: boundary hit",
                action=action_name,
                cell_type=self.WALL,
                hit_wall=True,
            )

        cell_type = int(self.grid[next_position])
        if cell_type == self.WALL:
            return StepResult(
                old_position=position,
                position=position,
                steps=next_steps,
                reward=self.REWARD_WALL,
                done=next_steps >= self.max_steps,
                valid=False,
                reason="Invalid move: wall hit",
                action=action_name,
                cell_type=cell_type,
                hit_wall=True,
            )

        if next_position == self.goal:
            return StepResult(
                old_position=position,
                position=next_position,
                steps=next_steps,
                reward=self.REWARD_GOAL,
                done=True,
                valid=True,
                reason="Reached the goal",
                action=action_name,
                cell_type=cell_type,
                reached_goal=True,
            )

        reward = self.REWARD_STEP
        reason_parts = ["Moved one step"]
        hit_trap = cell_type == self.TRAP
        revisited = next_position in visited

        if hit_trap:
            reward += self.REWARD_TRAP
            reason_parts.append("trap penalty")

        if revisited:
            reward += self.REWARD_REVISIT
            reason_parts.append("revisit penalty")

        done = next_steps >= self.max_steps
        if done:
            reason_parts.append("maximum steps reached")

        return StepResult(
            old_position=position,
            position=next_position,
            steps=next_steps,
            reward=reward,
            done=done,
            valid=True,
            reason=", ".join(reason_parts),
            action=action_name,
            cell_type=cell_type,
            hit_trap=hit_trap,
            revisited=revisited,
        )

    def shortest_path(
        self,
        start: tuple[int, int] | None = None,
        avoid_traps: bool = False,
    ) -> list[tuple[int, int]]:
        """Return one shortest path from a position to the goal.

        Walls are always blocked. When avoid_traps is true, trap cells are also
        blocked so the AI can race toward the goal without intentionally ending
        its run on a trap.
        """

        start = start or self.start
        parents: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        queue: deque[tuple[int, int]] = deque([start])

        while queue:
            current = queue.popleft()
            if current == self.goal:
                break
            for d_row, d_col in self.ACTION_MAP.values():
                next_pos = (current[0] + d_row, current[1] + d_col)
                if not self.in_bounds(next_pos):
                    continue
                cell_type = int(self.grid[next_pos])
                blocked_by_trap = avoid_traps and cell_type == self.TRAP
                if cell_type == self.WALL or blocked_by_trap or next_pos in parents:
                    continue
                parents[next_pos] = current
                queue.append(next_pos)

        if self.goal not in parents:
            return []

        path = []
        current: tuple[int, int] | None = self.goal
        while current is not None:
            path.append(current)
            current = parents[current]
        return list(reversed(path))

    def action_between(self, current: tuple[int, int], next_position: tuple[int, int]) -> int:
        """Return the action index needed to move from current to next_position."""

        delta = (next_position[0] - current[0], next_position[1] - current[1])
        for action, action_delta in self.ACTION_MAP.items():
            if action_delta == delta:
                return action
        raise ValueError("Positions are not adjacent.")

    def to_dict(self) -> dict:
        return {
            "grid_size": self.grid_size,
            "grid": self.grid.tolist(),
            "start": list(self.start),
            "goal": list(self.goal),
            "max_steps": self.max_steps,
            "actions": list(self.ACTIONS),
            "rewards": {
                "step": self.REWARD_STEP,
                "goal": self.REWARD_GOAL,
                "trap": self.REWARD_TRAP,
                "wall": self.REWARD_WALL,
                "revisit": self.REWARD_REVISIT,
            },
            "cell_types": {
                "empty": self.EMPTY,
                "wall": self.WALL,
                "trap": self.TRAP,
                "goal": self.GOAL,
                "start": self.START,
            },
        }
