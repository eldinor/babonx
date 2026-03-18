import {
  buildObservation,
  createEmptyKnowledge,
  revealAroundAgent,
  type AgentState,
  type MazeState,
} from "../core/maze";

const maze: MazeState = {
  width: 7,
  height: 7,
  grid: [
    [1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, 1],
    [1, 0, 1, 1, 1, 0, 1],
    [1, 0, 0, 0, 1, 0, 1],
    [1, 1, 1, 0, 1, 0, 1],
    [1, 0, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1],
  ],
  start: { x: 1, y: 1 },
  exit: { x: 5, y: 5 },
};

const agent: AgentState = {
  position: { x: maze.start.x, y: maze.start.y },
  steps: 0,
  lastAction: null,
};

const knowledge = createEmptyKnowledge(maze.width, maze.height);
revealAroundAgent(maze, knowledge, agent, 2);

export const sampleObservation = buildObservation(maze, knowledge, agent, {
  localWindowSize: 5,
});
