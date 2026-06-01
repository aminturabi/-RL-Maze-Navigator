import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Bot,
  BrainCircuit,
  LineChart,
  Pause,
  Play,
  RotateCcw,
} from "lucide-react";

function Controls({
  busy,
  humanBusy,
  aiBusy,
  training,
  autoPlaying,
  game,
  onStart,
  onReset,
  onTrain,
  onAiMove,
  onAutoPlay,
  onShowGraph,
  onMoveHuman,
}) {
  const gameFinished = Boolean(game?.game_over);
  const aiMoveBlocked = busy || training || autoPlaying || aiBusy || gameFinished || game?.ai?.done;
  const autoPlayBlocked = busy || training || aiBusy || gameFinished || game?.ai?.done;
  const humanBlocked = busy || training || humanBusy || gameFinished || game?.human?.done;

  return (
    <section className="controls-panel">
      <div className="section-heading">
        <h2>Controls</h2>
        <span>{autoPlaying ? "AI running" : "Manual mode"}</span>
      </div>

      <div className="button-grid">
        <button type="button" className="btn primary" onClick={onStart} disabled={busy || training}>
          <Play size={18} />
          <span>Start Game</span>
        </button>
        <button type="button" className="btn" onClick={onReset} disabled={busy || training}>
          <RotateCcw size={18} />
          <span>Reset Game</span>
        </button>
        <button type="button" className="btn train" onClick={onTrain} disabled={busy || training}>
          <BrainCircuit size={18} />
          <span>{training ? "Training..." : "Train AI"}</span>
        </button>
        <button type="button" className="btn" onClick={onAiMove} disabled={aiMoveBlocked}>
          <Bot size={18} />
          <span>AI Move</span>
        </button>
        <button type="button" className="btn" onClick={onAutoPlay} disabled={!autoPlaying && autoPlayBlocked}>
          {autoPlaying ? <Pause size={18} /> : <Bot size={18} />}
          <span>{autoPlaying ? "Stop AI" : "Auto Play AI"}</span>
        </button>
        <button type="button" className="btn" onClick={onShowGraph} disabled={busy || training}>
          <LineChart size={18} />
          <span>Show Training Graph</span>
        </button>
      </div>

      <div className="direction-pad" aria-label="Human movement controls">
        <button
          type="button"
          className="icon-btn up"
          onClick={() => onMoveHuman("UP")}
          disabled={humanBlocked}
          title="Move up"
          aria-label="Move up"
        >
          <ArrowUp size={22} />
        </button>
        <button
          type="button"
          className="icon-btn left"
          onClick={() => onMoveHuman("LEFT")}
          disabled={humanBlocked}
          title="Move left"
          aria-label="Move left"
        >
          <ArrowLeft size={22} />
        </button>
        <button
          type="button"
          className="icon-btn down"
          onClick={() => onMoveHuman("DOWN")}
          disabled={humanBlocked}
          title="Move down"
          aria-label="Move down"
        >
          <ArrowDown size={22} />
        </button>
        <button
          type="button"
          className="icon-btn right"
          onClick={() => onMoveHuman("RIGHT")}
          disabled={humanBlocked}
          title="Move right"
          aria-label="Move right"
        >
          <ArrowRight size={22} />
        </button>
      </div>
    </section>
  );
}

export default Controls;
