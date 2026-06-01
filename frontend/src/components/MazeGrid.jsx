const CELL_CLASS = {
  0: "empty",
  1: "wall",
  2: "trap",
  3: "goal",
  4: "start",
};

const CELL_LABEL = {
  1: "W",
  2: "!",
  3: "G",
  4: "S",
};

function samePosition(left, right) {
  return left && right && left[0] === right[0] && left[1] === right[1];
}

function MazeGrid({ game }) {
  if (!game) {
    return <div className="maze-loading">Loading maze...</div>;
  }

  return (
    <div
      className="maze-grid"
      style={{ "--grid-size": game.grid_size }}
      role="grid"
      aria-label="Maze grid"
    >
      {game.grid.map((row, rowIndex) =>
        row.map((cell, colIndex) => {
          const position = [rowIndex, colIndex];
          const hasHuman = samePosition(game.human.position, position);
          const hasAi = samePosition(game.ai.position, position);
          const isBoth = hasHuman && hasAi;

          return (
            <div
              className={`maze-cell ${CELL_CLASS[cell] || "empty"}`}
              key={`${rowIndex}-${colIndex}`}
              role="gridcell"
              aria-label={`Row ${rowIndex + 1}, column ${colIndex + 1}`}
            >
              {CELL_LABEL[cell] && <span className="cell-label">{CELL_LABEL[cell]}</span>}
              {(hasHuman || hasAi) && (
                <div className={`player-stack ${isBoth ? "both" : ""}`}>
                  {hasHuman && <span className="player-token human">H</span>}
                  {hasAi && <span className="player-token ai">AI</span>}
                </div>
              )}
            </div>
          );
        })
      )}
    </div>
  );
}

export default MazeGrid;
