# Human vs AI Reinforcement Learning Maze Navigator Web App

## 1. Title Page

**Project Title:** Human vs AI Reinforcement Learning Maze Navigator Web App  
**Course:** Machine Learning Lab  
**Lab:** Lab 13  
**Student:** Amin Khan  
**Registration No:** 23MDBCS495  
**University:** UET Mardan  
**Main Algorithm:** Q-Learning  
**Implementation:** Python FastAPI backend and React frontend  
**Date:** June 2026

## 2. Introduction

This project is a web-based reinforcement learning maze game. A human player and an AI agent start from the same starting cell and try to reach the goal cell. The AI is trained with Q-Learning, using rewards and penalties to learn a useful path through the maze.

The original notebook implementation trained one Q-Learning agent in an 8x8 maze. This web application converts that notebook logic into reusable Python modules and adds a playable React interface for classroom demonstration.

## 3. Project Objective

The objective is to build a Human vs AI game powered by reinforcement learning. The human player controls movement manually, while the AI uses a trained Q-table policy. The system also tracks score, penalties, steps, winner status, and training performance.

## 4. Reinforcement Learning Explanation

Reinforcement Learning is a machine learning approach where an agent learns by interacting with an environment. The agent observes the current state, chooses an action, receives a reward or penalty, and updates its behavior to maximize future reward.

In this project:

- The agent is the AI maze player.
- The environment is the 8x8 maze.
- The state is the current cell position.
- The actions are movement directions.
- The reward tells the AI whether the move was good or bad.

## 5. Q-Learning Explanation

Q-Learning is a value-based reinforcement learning algorithm. It stores expected future rewards in a Q-table. Each row represents a state and each column represents an action.

The Q-value update rule is:

```text
Q(state, action) = Q(state, action) + alpha * (reward + gamma * max(Q(next_state)) - Q(state, action))
```

Where:

- `alpha` is the learning rate.
- `gamma` is the discount factor.
- `reward` is the immediate reward.
- `max(Q(next_state))` is the best expected future reward.

The agent uses epsilon-greedy exploration during training. At the start, it explores many random actions. As training continues, epsilon decreases and the agent uses the learned Q-table more often.

## 6. State Space

The maze is an 8x8 grid, so there are:

```text
8 x 8 = 64 states
```

Each state is represented by the current grid cell:

```text
state_id = row * grid_size + column
```

## 7. Action Space

The action space contains four possible moves:

| Action | Meaning |
| --- | --- |
| UP | Move one row up |
| DOWN | Move one row down |
| LEFT | Move one column left |
| RIGHT | Move one column right |

## 8. Reward and Penalty Design

The reward system is based on the original notebook:

| Event | Reward |
| --- | ---: |
| Reach goal | +500 |
| Hit wall or boundary | -50 |
| Step into trap | -100 |
| Normal step | -1 |
| Revisit cell | -2 |

This reward design encourages the AI to reach the goal quickly, avoid walls, avoid traps, and avoid repeatedly visiting the same cells.

## 9. Training Process

The training process runs for a selected number of episodes. In each episode:

1. The AI starts at the start cell.
2. It chooses actions using epsilon-greedy exploration.
3. The environment returns the next state, reward, and done status.
4. The Q-table is updated.
5. Epsilon decays after the episode.
6. Episode reward, steps, success, and epsilon are recorded.

After training, the Q-table is saved to:

```text
backend/model/q_table.npy
```

The reward graph is saved to:

```text
backend/static/training_rewards.png
```

## 10. Human vs AI Gameplay

The web app allows both players to use the same maze:

- The human player moves with arrow buttons or keyboard arrow keys.
- The AI moves with the greedy policy from the trained Q-table.
- The first player to reach the goal is declared the winner.
- Human and AI scores are tracked separately.
- The scoreboard shows steps, rewards, penalties, wall hits, and trap hits.

Messages such as `Human reached the goal`, `AI reached the goal`, and `Invalid move: wall hit` are displayed in the interface.

## 11. System Architecture

```text
React Frontend
  |
  | HTTP requests
  v
FastAPI Backend
  |
  | uses
  v
Maze Environment + Q-Learning Agent
  |
  | saves
  v
Q-table file + Training graph
```

Backend responsibilities:

- Maze environment
- Reward and penalty logic
- Q-Learning agent
- Training loop
- Q-table save/load
- API endpoints

Frontend responsibilities:

- Visual maze grid
- Human controls
- AI controls
- Scoreboard
- Status messages
- Training graph display

## 12. Screenshots Section

Main web app screenshot:

![Main web app](../screenshots/app-main.png)

Training reward graph:

![Training reward graph](../backend/static/training_rewards.png)

## 13. Training Graph Explanation

The training graph shows total reward per episode. Early episodes usually have low rewards because the AI explores random moves and often hits walls, traps, or revisits cells. As training continues, the moving average improves because the Q-table learns better actions for each state.

A higher reward trend means the agent is reaching the goal more often and taking fewer bad moves.

## 14. Results

The included Q-table was trained for 2500 episodes on the deterministic demo maze. The final training run produced:

| Metric | Value |
| --- | ---: |
| Episodes | 2500 |
| Final success rate | 100.0% |
| Final epsilon | 0.01 |
| Greedy policy path length | 16 steps |
| Greedy policy reward | 485 |
| Goal reached by saved policy | Yes |

The Q-Learning agent learns a policy for moving from the bottom-left start cell to the top-right goal cell. The saved deterministic maze makes the classroom demo repeatable.

The web app successfully demonstrates:

- Human vs AI gameplay
- Reward and penalty updates
- Separate score tracking
- Q-table based AI movement
- Training graph generation
- Web deployment-ready frontend and backend

## 15. Conclusion

This project shows how reinforcement learning can be converted from a notebook experiment into a usable web application. Q-Learning is simple, understandable, and effective for a small grid maze. The final system is suitable for a Machine Learning Lab demo because it shows training, decision making, scoring, and gameplay in one interface.

## 16. Future Work

- Add a DQN version for larger or more complex mazes.
- Add random maze generation from the frontend.
- Add difficulty levels.
- Add multiple AI agents.
- Add path visualization for the AI policy.
- Deploy the frontend and backend online for public access.
