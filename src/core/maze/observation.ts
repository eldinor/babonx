import {
  type Action,
  type AgentKnowledge,
  type AgentState,
  type MazeState,
  type ModelInput,
  type ObservationConfig,
  type ObservationSample,
} from "./types";

const ACTION_DELTAS: Record<Action, { dx: number; dy: number }> = {
  0: { dx: 0, dy: -1 },
  1: { dx: 1, dy: 0 },
  2: { dx: 0, dy: 1 },
  3: { dx: -1, dy: 0 },
};

export function createEmptyKnowledge(width: number, height: number): AgentKnowledge {
  return {
    explored: createGrid(width, height, 0),
    walls: createGrid(width, height, 0),
    visited: createGrid(width, height, 0),
  };
}

export function revealAroundAgent(
  maze: MazeState,
  knowledge: AgentKnowledge,
  agent: AgentState,
  radius = 2,
): void {
  for (let dy = -radius; dy <= radius; dy += 1) {
    for (let dx = -radius; dx <= radius; dx += 1) {
      const x = agent.position.x + dx;
      const y = agent.position.y + dy;

      if (!isInsideMaze(maze, x, y)) {
        continue;
      }

      knowledge.explored[y][x] = 1;
      knowledge.walls[y][x] = maze.grid[y][x];
    }
  }

  knowledge.visited[agent.position.y][agent.position.x] += 1;
}

export function buildObservation(
  maze: MazeState,
  knowledge: AgentKnowledge,
  agent: AgentState,
  config: ObservationConfig,
): ObservationSample {
  const localWindowSize = normalizeWindowSize(config.localWindowSize);
  const localTensor = buildLocalTensor(maze, knowledge, agent, localWindowSize);
  const globalTensor = buildGlobalTensor(maze, knowledge);
  const scalarTensor = buildScalarTensor(maze, knowledge, agent);
  const validActions = getValidActions(maze, agent);

  return {
    input: {
      localTensor,
      globalTensor,
      scalarTensor,
      localShape: [1, 3, localWindowSize, localWindowSize] as const,
      globalShape: [1, 2, maze.height, maze.width] as const,
      scalarShape: [1, 7] as const,
    },
    validActions,
  };
}

export function getValidActions(maze: MazeState, agent: AgentState): Action[] {
  const validActions: Action[] = [];

  for (const action of [0, 1, 2, 3] as const) {
    const delta = ACTION_DELTAS[action];
    const nextX = agent.position.x + delta.dx;
    const nextY = agent.position.y + delta.dy;

    if (!isInsideMaze(maze, nextX, nextY)) {
      continue;
    }

    if (maze.grid[nextY][nextX] === 1) {
      continue;
    }

    validActions.push(action);
  }

  return validActions;
}

function buildLocalTensor(
  maze: MazeState,
  knowledge: AgentKnowledge,
  agent: AgentState,
  localWindowSize: number,
): Float32Array {
  const radius = Math.floor(localWindowSize / 2);
  const channelSize = localWindowSize * localWindowSize;
  const tensor = new Float32Array(3 * channelSize);

  for (let row = 0; row < localWindowSize; row += 1) {
    for (let col = 0; col < localWindowSize; col += 1) {
      const worldX = agent.position.x + col - radius;
      const worldY = agent.position.y + row - radius;
      const localIndex = row * localWindowSize + col;

      if (!isInsideMaze(maze, worldX, worldY)) {
        tensor[localIndex] = 1;
        continue;
      }

      const explored = knowledge.explored[worldY][worldX];
      const knownWall = explored === 1 ? knowledge.walls[worldY][worldX] : 0;
      const knownFree = explored === 1 && knownWall === 0 ? 1 : 0;
      const visited = normalizeVisitCount(knowledge.visited[worldY][worldX]);

      tensor[localIndex] = knownWall;
      tensor[channelSize + localIndex] = knownFree;
      tensor[channelSize * 2 + localIndex] = visited;
    }
  }

  return tensor;
}

function buildGlobalTensor(maze: MazeState, knowledge: AgentKnowledge): Float32Array {
  const channelSize = maze.width * maze.height;
  const tensor = new Float32Array(2 * channelSize);

  for (let y = 0; y < maze.height; y += 1) {
    for (let x = 0; x < maze.width; x += 1) {
      const index = y * maze.width + x;
      tensor[index] = knowledge.explored[y][x];
      tensor[channelSize + index] = normalizeVisitCount(knowledge.visited[y][x]);
    }
  }

  return tensor;
}

function buildScalarTensor(maze: MazeState, knowledge: AgentKnowledge, agent: AgentState): Float32Array {
  const lastAction = oneHotAction(agent.lastAction);
  const exitDiscovered = knowledge.explored[maze.exit.y][maze.exit.x] === 1 ? 1 : 0;

  return new Float32Array([
    normalizeCoordinate(agent.position.x, maze.width),
    normalizeCoordinate(agent.position.y, maze.height),
    exitDiscovered,
    lastAction[0],
    lastAction[1],
    lastAction[2],
    lastAction[3],
  ]);
}

function oneHotAction(action: Action | null): [number, number, number, number] {
  if (action === null) {
    return [0, 0, 0, 0];
  }

  const values: [number, number, number, number] = [0, 0, 0, 0];
  values[action] = 1;
  return values;
}

function normalizeCoordinate(value: number, max: number): number {
  if (max <= 1) {
    return 0;
  }

  return value / (max - 1);
}

function normalizeVisitCount(visitCount: number): number {
  return Math.min(visitCount, 4) / 4;
}

function normalizeWindowSize(windowSize: number): number {
  if (windowSize < 3 || windowSize % 2 === 0) {
    throw new Error("localWindowSize must be an odd number greater than or equal to 3");
  }

  return windowSize;
}

function createGrid(width: number, height: number, fillValue: number): number[][] {
  return Array.from({ length: height }, () => Array.from({ length: width }, () => fillValue));
}

function isInsideMaze(maze: MazeState, x: number, y: number): boolean {
  return x >= 0 && x < maze.width && y >= 0 && y < maze.height;
}

export function toOrtFeeds(input: ModelInput) {
  return {
    local_input: input.localTensor,
    global_input: input.globalTensor,
    scalar_input: input.scalarTensor,
  };
}
