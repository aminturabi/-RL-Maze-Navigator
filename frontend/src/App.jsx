import { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, Loader2 } from "lucide-react";

import Controls from "./components/Controls.jsx";
import MazeGrid from "./components/MazeGrid.jsx";
import ScoreBoard from "./components/ScoreBoard.jsx";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

async function apiRequest(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  if (!response.ok) {
    let message = `Request failed with status ${response.status}`;
    try {
      const errorBody = await response.json();
      message = errorBody.detail || message;
    } catch {
      message = response.statusText || message;
    }
    throw new Error(message);
  }

  return response.json();
}

function App() {
  const [game, setGame] = useState(null);
  const [message, setMessage] = useState("Loading game...");
  const [busy, setBusy] = useState(false);
  const [humanBusy, setHumanBusy] = useState(false);
  const [aiBusy, setAiBusy] = useState(false);
  const [training, setTraining] = useState(false);
  const [autoPlaying, setAutoPlaying] = useState(false);
  const [showGraph, setShowGraph] = useState(false);
  const [graphVersion, setGraphVersion] = useState(Date.now());
  const busyRef = useRef(false);
  const humanBusyRef = useRef(false);
  const aiBusyRef = useRef(false);
  const requestEpochRef = useRef(0);
  const autoPlayRunRef = useRef(0);

  const stopAutoPlay = useCallback(() => {
    autoPlayRunRef.current += 1;
    setAutoPlaying(false);
  }, []);

  const applyGameState = useCallback((nextState) => {
    setGame(nextState);
    setMessage(nextState.status_message || "Game state updated.");
    if (nextState.game_over || nextState.ai?.done) {
      stopAutoPlay();
    }
  }, [stopAutoPlay]);

  const loadState = useCallback(async () => {
    try {
      const state = await apiRequest("/state");
      applyGameState(state);
    } catch (error) {
      setMessage(error.message);
    }
  }, [applyGameState]);

  useEffect(() => {
    loadState();
  }, [loadState]);

  const runAction = useCallback(
    async (task, { bumpEpoch = false } = {}) => {
      if (busyRef.current) {
        return;
      }
      const epoch = bumpEpoch ? requestEpochRef.current + 1 : requestEpochRef.current;
      if (bumpEpoch) {
        requestEpochRef.current = epoch;
      }
      busyRef.current = true;
      setBusy(true);
      try {
        const nextState = await task();
        if (epoch === requestEpochRef.current) {
          applyGameState(nextState);
        }
      } catch (error) {
        setMessage(error.message);
      } finally {
        busyRef.current = false;
        setBusy(false);
      }
    },
    [applyGameState]
  );

  const resetGame = useCallback(() => {
    stopAutoPlay();
    runAction(() => apiRequest("/reset", { method: "POST", body: "{}" }), { bumpEpoch: true });
  }, [runAction, stopAutoPlay]);

  const moveHuman = useCallback(
    async (action) => {
      if (!game || game.game_over || game.human.done || training || busyRef.current || humanBusyRef.current) {
        return;
      }
      const epoch = requestEpochRef.current;
      humanBusyRef.current = true;
      setHumanBusy(true);
      try {
        const nextState = await apiRequest("/move-human", {
          method: "POST",
          body: JSON.stringify({ action }),
        });
        if (epoch === requestEpochRef.current) {
          applyGameState(nextState);
        }
      } catch (error) {
        setMessage(error.message);
      } finally {
        humanBusyRef.current = false;
        setHumanBusy(false);
      }
    },
    [applyGameState, game, training]
  );

  const moveAiOnce = useCallback(async () => {
    return apiRequest("/move-ai", { method: "POST", body: "{}" });
  }, []);

  const moveAi = useCallback(async () => {
    if (!game || game.game_over || game.ai.done || training || busyRef.current || aiBusyRef.current) {
      return;
    }
    const epoch = requestEpochRef.current;
    aiBusyRef.current = true;
    setAiBusy(true);
    try {
      const nextState = await moveAiOnce();
      if (epoch === requestEpochRef.current) {
        applyGameState(nextState);
      }
    } catch (error) {
      setMessage(error.message);
    } finally {
      aiBusyRef.current = false;
      setAiBusy(false);
    }
  }, [applyGameState, game, moveAiOnce, training]);

  const trainAi = useCallback(async () => {
    stopAutoPlay();
    const epoch = requestEpochRef.current + 1;
    requestEpochRef.current = epoch;
    setTraining(true);
    setMessage("Training AI with Q-Learning...");
    try {
      const nextState = await apiRequest("/train", {
        method: "POST",
        body: JSON.stringify({ episodes: 2500 }),
      });
      if (epoch === requestEpochRef.current) {
        applyGameState(nextState);
        setGraphVersion(Date.now());
        setShowGraph(true);
      }
    } catch (error) {
      setMessage(error.message);
    } finally {
      setTraining(false);
    }
  }, [applyGameState, stopAutoPlay]);

  const toggleAutoPlay = useCallback(() => {
    if (autoPlaying) {
      stopAutoPlay();
      return;
    }
    if (!game || game.game_over || game.ai.done) {
      return;
    }
    setAutoPlaying(true);
  }, [autoPlaying, game, stopAutoPlay]);

  useEffect(() => {
    if (!autoPlaying) {
      return undefined;
    }

    let cancelled = false;
    autoPlayRunRef.current += 1;
    const runId = autoPlayRunRef.current;

    const tick = async () => {
      if (busyRef.current || aiBusyRef.current || cancelled || runId !== autoPlayRunRef.current) {
        return;
      }
      const epoch = requestEpochRef.current;
      aiBusyRef.current = true;
      setAiBusy(true);
      try {
        const nextState = await moveAiOnce();
        if (!cancelled && runId === autoPlayRunRef.current && epoch === requestEpochRef.current) {
          applyGameState(nextState);
          if (nextState.game_over || nextState.ai.done) {
            stopAutoPlay();
          }
        }
      } catch (error) {
        if (!cancelled && runId === autoPlayRunRef.current) {
          setMessage(error.message);
          stopAutoPlay();
        }
      } finally {
        aiBusyRef.current = false;
        setAiBusy(false);
      }
    };

    tick();
    const intervalId = window.setInterval(tick, 550);
    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, [autoPlaying, applyGameState, moveAiOnce, stopAutoPlay]);

  useEffect(() => {
    const keyMap = {
      ArrowUp: "UP",
      ArrowDown: "DOWN",
      ArrowLeft: "LEFT",
      ArrowRight: "RIGHT",
    };

    const handleKeyDown = (event) => {
      const action = keyMap[event.key];
      if (!action) {
        return;
      }
      event.preventDefault();
      moveHuman(action);
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [moveHuman]);

  const graphUrl = `${API_BASE}/training-graph?version=${graphVersion}`;
  const statusType = game?.game_over ? "success" : message.toLowerCase().includes("invalid") ? "warning" : "info";

  return (
    <main className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">Machine Learning Lab 13</p>
          <h1>Human vs AI RL Maze Navigator</h1>
        </div>
        <div className={`training-pill ${game?.trained ? "ready" : "pending"}`}>
          {game?.trained ? <CheckCircle2 size={18} /> : <AlertCircle size={18} />}
          <span>{game?.trained ? "Q-table ready" : "Train AI"}</span>
        </div>
      </header>

      <section className={`status-strip ${statusType}`}>
        {training ? <Loader2 className="spin" size={18} /> : <CheckCircle2 size={18} />}
        <span>{message}</span>
      </section>

      <div className="layout">
        <section className="maze-panel" aria-label="Maze game board">
          <MazeGrid game={game} />
        </section>

        <aside className="side-panel">
          <ScoreBoard game={game} />
          <Controls
            busy={busy}
            humanBusy={humanBusy}
            aiBusy={aiBusy}
            training={training}
            autoPlaying={autoPlaying}
            game={game}
            onStart={resetGame}
            onReset={resetGame}
            onTrain={trainAi}
            onAiMove={moveAi}
            onAutoPlay={toggleAutoPlay}
            onShowGraph={() => {
              setGraphVersion(Date.now());
              setShowGraph((current) => !current);
            }}
            onMoveHuman={moveHuman}
          />
        </aside>
      </div>

      {showGraph && (
        <section className="graph-panel" aria-label="Training graph">
          <div className="section-heading">
            <h2>Training Reward vs Episode</h2>
            <span>{game?.training_summary?.episodes || 2500} episodes</span>
          </div>
          {game?.training_graph_available ? (
            <img src={graphUrl} alt="Q-Learning reward vs episode graph" />
          ) : (
            <p className="empty-note">Train the AI to generate the reward graph.</p>
          )}
        </section>
      )}
    </main>
  );
}

export default App;
