import type { CellType, MazeState, Vec2 } from "./types";

export interface MazeGeneratorOptions {
  width: number;
  height: number;
}

export function generateMaze(options: MazeGeneratorOptions): MazeState {
  const width = ensureOdd(options.width);
  const height = ensureOdd(options.height);
  const grid = createFilledGrid(width, height, 1);
  const stack: Vec2[] = [];
  const start = { x: 1, y: 1 };
  const exit = { x: width - 2, y: height - 2 };

  grid[start.y][start.x] = 0;
  stack.push(start);

  while (stack.length > 0) {
    const current = stack[stack.length - 1];
    const neighbors = shuffledNeighbors(current, width, height).filter((neighbor) => grid[neighbor.y][neighbor.x] === 1);

    if (neighbors.length === 0) {
      stack.pop();
      continue;
    }

    const next = neighbors[0];
    const wallX = current.x + (next.x - current.x) / 2;
    const wallY = current.y + (next.y - current.y) / 2;

    grid[wallY][wallX] = 0;
    grid[next.y][next.x] = 0;
    stack.push(next);
  }

  grid[exit.y][exit.x] = 0;

  return {
    width,
    height,
    grid,
    start,
    exit,
  };
}

function shuffledNeighbors(cell: Vec2, width: number, height: number): Vec2[] {
  const candidates = [
    { x: cell.x, y: cell.y - 2 },
    { x: cell.x + 2, y: cell.y },
    { x: cell.x, y: cell.y + 2 },
    { x: cell.x - 2, y: cell.y },
  ].filter((candidate) => candidate.x > 0 && candidate.x < width - 1 && candidate.y > 0 && candidate.y < height - 1);

  for (let index = candidates.length - 1; index > 0; index -= 1) {
    const swapIndex = Math.floor(Math.random() * (index + 1));
    const temp = candidates[index];
    candidates[index] = candidates[swapIndex];
    candidates[swapIndex] = temp;
  }

  return candidates;
}

function createFilledGrid(width: number, height: number, fillValue: CellType): CellType[][] {
  return Array.from({ length: height }, () => Array.from({ length: width }, () => fillValue));
}

function ensureOdd(value: number): number {
  return value % 2 === 0 ? value + 1 : value;
}
