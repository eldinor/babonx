export type CellType = 0 | 1;
// 0 = free, 1 = wall

export interface Vec2 {
  x: number;
  y: number;
}

export type Action = 0 | 1 | 2 | 3;
// 0 = up, 1 = right, 2 = down, 3 = left

export interface MazeState {
  width: number;
  height: number;
  grid: CellType[][];
  start: Vec2;
  exit: Vec2;
}

export interface AgentKnowledge {
  explored: number[][];
  walls: number[][];
  visited: number[][];
}

export interface AgentState {
  position: Vec2;
  steps: number;
  lastAction: Action | null;
}

export interface EpisodeState {
  maze: MazeState;
  agent: AgentState;
  knowledge: AgentKnowledge;
  done: boolean;
  success: boolean;
}

export interface ObservationConfig {
  localWindowSize: number;
}

export interface ModelInput {
  localTensor: Float32Array;
  globalTensor: Float32Array;
  scalarTensor: Float32Array;
  localShape: readonly [1, 3, number, number];
  globalShape: readonly [1, 2, number, number];
  scalarShape: readonly [1, 7];
}

export interface ObservationSample {
  input: ModelInput;
  validActions: Action[];
}

export interface TransitionResult {
  reward: number;
  discoveredNewCell: boolean;
  revisitedCell: boolean;
  blocked: boolean;
  reversedMove: boolean;
  discoveredExit: boolean;
  exitWasKnown: boolean;
  movedCloserToKnownExit: boolean;
  movedFartherFromKnownExit: boolean;
}
