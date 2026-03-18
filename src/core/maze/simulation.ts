import { buildObservation, createEmptyKnowledge, revealAroundAgent } from "./observation";
import type {
  Action,
  AgentState,
  EpisodeState,
  MazeState,
  ObservationConfig,
  ObservationSample,
  TransitionResult,
  Vec2,
} from "./types";

const ACTION_DELTAS: Record<Action, Vec2> = {
  0: { x: 0, y: -1 },
  1: { x: 1, y: 0 },
  2: { x: 0, y: 1 },
  3: { x: -1, y: 0 },
};

export interface MazeSimulationOptions {
  visionRadius?: number;
  localWindowSize?: number;
  maxSteps?: number;
}

export interface SimulationSnapshot {
  episode: EpisodeState;
  observation: ObservationSample;
}

export interface SimulationStepResult extends SimulationSnapshot {
  transition: TransitionResult;
}

export class MazeSimulation {
  private readonly config: Required<MazeSimulationOptions>;
  private episode: EpisodeState;

  public constructor(maze: MazeState, options: MazeSimulationOptions = {}) {
    this.config = {
      visionRadius: options.visionRadius ?? 2,
      localWindowSize: options.localWindowSize ?? 5,
      maxSteps: options.maxSteps ?? maze.width * maze.height * 4,
    };
    this.episode = createEpisode(maze);
    revealAroundAgent(maze, this.episode.knowledge, this.episode.agent, this.config.visionRadius);
  }

  public getSnapshot(): SimulationSnapshot {
    return {
      episode: structuredClone(this.episode),
      observation: this.buildObservation(),
    };
  }

  public step(action: Action): SimulationStepResult {
    if (this.episode.done) {
      return {
        ...this.getSnapshot(),
        transition: {
          reward: 0,
          discoveredNewCell: false,
          revisitedCell: false,
          blocked: false,
          reversedMove: false,
          discoveredExit: false,
          exitWasKnown: this.isExitKnown(),
          movedCloserToKnownExit: false,
          movedFartherFromKnownExit: false,
        },
      };
    }

    const previousAction = this.episode.agent.lastAction;
    const exitWasKnown = this.isExitKnown();
    const previousDistanceToExit = manhattanDistance(this.episode.agent.position, this.episode.maze.exit);
    const nextPosition = projectPosition(this.episode.agent, action);
    const isBlocked =
      nextPosition.x < 0 ||
      nextPosition.x >= this.episode.maze.width ||
      nextPosition.y < 0 ||
      nextPosition.y >= this.episode.maze.height ||
      this.episode.maze.grid[nextPosition.y][nextPosition.x] === 1;
    const targetX = isBlocked ? this.episode.agent.position.x : nextPosition.x;
    const targetY = isBlocked ? this.episode.agent.position.y : nextPosition.y;
    const wasExplored = this.episode.knowledge.explored[targetY][targetX] === 1;
    const visitCount = this.episode.knowledge.visited[targetY][targetX];
    const reversedMove = previousAction !== null && getOppositeAction(previousAction) === action;

    this.episode.agent.lastAction = action;
    this.episode.agent.steps += 1;

    if (!isBlocked) {
      this.episode.agent.position = nextPosition;
    }

    revealAroundAgent(
      this.episode.maze,
      this.episode.knowledge,
      this.episode.agent,
      this.config.visionRadius,
    );
    const exitIsKnown = this.isExitKnown();
    const currentDistanceToExit = manhattanDistance(this.episode.agent.position, this.episode.maze.exit);

    this.episode.success =
      this.episode.agent.position.x === this.episode.maze.exit.x &&
      this.episode.agent.position.y === this.episode.maze.exit.y;
    this.episode.done = this.episode.success || this.episode.agent.steps >= this.config.maxSteps;

    const transition = evaluateTransition({
      success: this.episode.success,
      blocked: isBlocked,
      discoveredNewCell: !wasExplored,
      revisitedCell: visitCount > 0,
      reversedMove,
      discoveredExit: !exitWasKnown && exitIsKnown,
      exitWasKnown,
      movedCloserToKnownExit: exitIsKnown && currentDistanceToExit < previousDistanceToExit,
      movedFartherFromKnownExit: exitWasKnown && currentDistanceToExit > previousDistanceToExit,
    });

    return {
      ...this.getSnapshot(),
      transition,
    };
  }

  private buildObservation(): ObservationSample {
    const observationConfig: ObservationConfig = {
      localWindowSize: this.config.localWindowSize,
    };

    return buildObservation(this.episode.maze, this.episode.knowledge, this.episode.agent, observationConfig);
  }

  private isExitKnown(): boolean {
    return this.episode.knowledge.explored[this.episode.maze.exit.y][this.episode.maze.exit.x] === 1;
  }
}

function createEpisode(maze: MazeState): EpisodeState {
  const agent: AgentState = {
    position: { x: maze.start.x, y: maze.start.y },
    steps: 0,
    lastAction: null,
  };

  return {
    maze,
    agent,
    knowledge: createEmptyKnowledge(maze.width, maze.height),
    done: false,
    success: false,
  };
}

function projectPosition(agent: AgentState, action: Action): Vec2 {
  const delta = ACTION_DELTAS[action];
  return {
    x: agent.position.x + delta.x,
    y: agent.position.y + delta.y,
  };
}

function evaluateTransition(input: {
  success: boolean;
  blocked: boolean;
  discoveredNewCell: boolean;
  revisitedCell: boolean;
  reversedMove: boolean;
  discoveredExit: boolean;
  exitWasKnown: boolean;
  movedCloserToKnownExit: boolean;
  movedFartherFromKnownExit: boolean;
}): TransitionResult {
  let reward = -0.02;

  if (input.blocked) {
    reward -= 0.2;
  }

  if (input.discoveredNewCell) {
    reward += 0.03;
  }

  if (input.revisitedCell) {
    reward -= 0.05;
  }

  if (input.reversedMove) {
    reward -= 0.12;
  }

  if (input.discoveredExit) {
    reward += 0.75;
  }

  if (input.movedCloserToKnownExit) {
    reward += 0.08;
  }

  if (input.movedFartherFromKnownExit) {
    reward -= 0.1;
  }

  if (input.success) {
    reward += 10;
  }

  return {
    reward,
    discoveredNewCell: input.discoveredNewCell,
    revisitedCell: input.revisitedCell,
    blocked: input.blocked,
    reversedMove: input.reversedMove,
    discoveredExit: input.discoveredExit,
    exitWasKnown: input.exitWasKnown,
    movedCloserToKnownExit: input.movedCloserToKnownExit,
    movedFartherFromKnownExit: input.movedFartherFromKnownExit,
  };
}

function getOppositeAction(action: Action): Action {
  switch (action) {
    case 0:
      return 2;
    case 1:
      return 3;
    case 2:
      return 0;
    case 3:
      return 1;
  }
}

function manhattanDistance(left: Vec2, right: Vec2): number {
  return Math.abs(left.x - right.x) + Math.abs(left.y - right.y);
}
