import {
  COLS,
  ROWS,
  type CellValue,
  type GameStateData,
} from "../types/game";

export function createEmptyBoard(): CellValue[][] {
  return Array.from({ length: ROWS }, () => Array<CellValue>(COLS).fill(0));
}

export function createInitialGameState(): GameStateData {
  return {
    board: createEmptyBoard(),
    moves: [],
    move_count: 0,
    legal_moves: [0, 1, 2, 3, 4, 5, 6],
    last_move: null,
    status: "IN_PROGRESS",
    winner: null,
    is_terminal: false,
    is_draw: false,
    next_player: 1,
    winning_cells: [],
    position_id: "live_empty",
  };
}

export function getLandingRow(board: CellValue[][], col: number): number | null {
  if (col < 0 || col >= COLS) return null;
  for (let row = ROWS - 1; row >= 0; row -= 1) {
    if (board[row][col] === 0) {
      return row;
    }
  }
  return null;
}

/**
 * Computes which 1-based move index occupies each cell strictly for stable
 * React animation keys (does NOT enforce game rules; board comes from Python).
 */
export function buildMoveNumberGrid(moves: readonly number[]): (number | null)[][] {
  const heights = Array<number>(COLS).fill(ROWS - 1);
  const grid: (number | null)[][] = Array.from({ length: ROWS }, () =>
    Array<number | null>(COLS).fill(null)
  );

  moves.forEach((col, index) => {
    if (col >= 0 && col < COLS && heights[col] >= 0) {
      grid[heights[col]][col] = index + 1;
      heights[col] -= 1;
    }
  });

  return grid;
}

export function isSameMoveSequence(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}
