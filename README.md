# Human vs AI Reinforcement Learning Maze Navigator Web App

This project converts the original Jupyter Notebook maze navigator into a complete web application. A human player races an AI agent in the same maze. The AI uses Q-Learning, an epsilon-greedy training policy, a saved Q-table, and a reward/penalty system based on the notebook logic.

## Features

- Human vs AI maze gameplay
- Q-Learning training with epsilon-greedy exploration
- Saved Q-table in `backend/model/q_table.npy`
- Reward graph saved as `backend/static/training_rewards.png`
- Human movement using buttons or keyboard arrow keys
- AI single-step movement and auto-play mode
- Separate human and AI score, steps, rewards, penalties, wall hits, and trap hits
- FastAPI backend with clean RL modules
- React frontend with a visual maze grid
- Markdown project report in `report/Project_Report.md`

## Technologies Used

- Python
- FastAPI
- NumPy
- Matplotlib
- React
- Vite
- Lucide React icons

## Project Structure

```text
backend/
  main.py
  environment.py
  q_learning_agent.py
  train.py
  model/
    q_table.npy
  static/
    training_rewards.png
frontend/
  package.json
  index.html
  src/
    App.jsx
    main.jsx
    components/
      MazeGrid.jsx
      Controls.jsx
      ScoreBoard.jsx
    styles.css
report/
  Project_Report.md
screenshots/
README.md
requirements.txt
```

## How to Run the Backend

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Backend health check:

```text
http://127.0.0.1:8000/health
```

FastAPI documentation:

```text
http://127.0.0.1:8000/docs
```

## How to Run the Frontend

Open a second terminal from the project root:

```powershell
cd frontend
npm install
npm run dev
```

Open the React app:

```text
http://127.0.0.1:5173
```

If your backend is deployed somewhere else, set the API URL before starting Vite:

```powershell
$env:VITE_API_BASE_URL="https://your-backend-url"
npm run dev
```

## How to Train the AI

Use either method:

1. Click **Train AI** in the web app.
2. Run the training script from the project root:

```powershell
python -m backend.train --episodes 2500
```

Training creates or updates:

- `backend/model/q_table.npy`
- `backend/static/training_rewards.png`

## How to Play the Game

1. Start the backend.
2. Start the frontend.
3. Click **Start Game**.
4. Move the human player with the arrow buttons or keyboard arrow keys.
5. Click **AI Move** for one AI step.
6. Click **Auto Play AI** to let the AI keep moving.
7. Click **Show Training Graph** to view reward vs episode.

The first player to reach the goal wins. Scores update after every move.

## API Endpoints

- `GET /health` confirms the backend is running.
- `GET /state` returns the current maze and game state.
- `POST /reset` resets human and AI positions and scores.
- `POST /move-human` moves the human player using an action such as `UP`.
- `POST /move-ai` moves the AI using the greedy Q-table policy.
- `POST /train` trains the Q-Learning agent and saves the Q-table.
- `GET /training-graph` returns the reward graph image.

## Deployment Instructions

### Backend Deployment

Deploy the backend folder to a Python hosting service such as Render, Railway, or an Azure Web App.

Recommended start command:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port $PORT
```

Set `ALLOWED_ORIGINS` to the frontend URL:

```text
ALLOWED_ORIGINS=https://your-frontend-url
```

### Frontend Deployment

Deploy the `frontend` folder to Vercel, Netlify, or any static hosting service.

Build command:

```bash
npm run build
```

Output folder:

```text
dist
```

Set this environment variable in the frontend deployment:

```text
VITE_API_BASE_URL=https://your-backend-url
```

## Demo Video Checklist

- Show the notebook files that inspired the project.
- Start the backend and show `/health`.
- Start the frontend and open the game.
- Click **Train AI** and show the training graph.
- Move the human with keyboard arrows.
- Use **AI Move**.
- Use **Auto Play AI**.
- Show the scoreboard changing.
- Show a player reaching the goal.
- Briefly show the report and source code folders.
