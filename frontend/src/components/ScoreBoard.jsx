function formatScore(value) {
  if (value > 0) {
    return `+${value}`;
  }
  return `${value}`;
}

function PlayerStats({ title, player, accent }) {
  return (
    <div className={`score-column ${accent}`}>
      <div className="player-heading">
        <span className="player-dot" />
        <h3>{title}</h3>
      </div>
      <dl>
        <div>
          <dt>Score</dt>
          <dd>{formatScore(player.score)}</dd>
        </div>
        <div>
          <dt>Steps</dt>
          <dd>{player.steps}</dd>
        </div>
        <div>
          <dt>Last Reward</dt>
          <dd>{formatScore(player.last_reward)}</dd>
        </div>
        <div>
          <dt>Rewards</dt>
          <dd>{formatScore(player.reward_total)}</dd>
        </div>
        <div>
          <dt>Penalties</dt>
          <dd>{formatScore(player.penalty_total)}</dd>
        </div>
        <div>
          <dt>Wall Hits</dt>
          <dd>{player.wall_hits}</dd>
        </div>
        <div>
          <dt>Traps</dt>
          <dd>{player.trap_hits}</dd>
        </div>
      </dl>
    </div>
  );
}

function ScoreBoard({ game }) {
  if (!game) {
    return (
      <section className="score-panel">
        <div className="section-heading">
          <h2>Scoreboard</h2>
          <span>Loading</span>
        </div>
      </section>
    );
  }

  return (
    <section className="score-panel">
      <div className="section-heading">
        <h2>Scoreboard</h2>
        <span>{game.winner ? `${game.winner} won` : `${game.max_steps} max steps`}</span>
      </div>
      <div className="score-grid">
        <PlayerStats title="Human" player={game.human} accent="human" />
        <PlayerStats title="AI Agent" player={game.ai} accent="ai" />
      </div>
    </section>
  );
}

export default ScoreBoard;
