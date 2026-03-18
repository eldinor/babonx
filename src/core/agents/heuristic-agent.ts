import type { Action, ObservationSample } from "../maze";
import type { AgentDecision, MazePolicyAgent } from "./types";

const ACTION_NAMES: Record<Action, string> = {
  0: "up",
  1: "right",
  2: "down",
  3: "left",
};

export class HeuristicMazeAgent implements MazePolicyAgent {
  public readonly id = "heuristic";

  public async decide(observation: ObservationSample): Promise<AgentDecision> {
    const scores = scoreActions(observation);
    const sortedActions = [...observation.validActions].sort((left, right) => scores[right] - scores[left]);
    const action = sortedActions[0] ?? 0;

    return {
      action,
      logits: [scores[0], scores[1], scores[2], scores[3]],
      source: "heuristic",
    };
  }
}

function scoreActions(observation: ObservationSample): Record<Action, number> {
  const validSet = new Set<Action>(observation.validActions);
  const localSize = observation.input.localShape[2];
  const radius = Math.floor(localSize / 2);
  const visitedOffset = localSize * localSize * 2;

  const scores: Record<Action, number> = {
    0: -1000,
    1: -1000,
    2: -1000,
    3: -1000,
  };

  for (const action of [0, 1, 2, 3] as const) {
    if (!validSet.has(action)) {
      continue;
    }

    const target = localIndexForAction(action, localSize, radius);
    const visited = observation.input.localTensor[visitedOffset + target];
    const revisitPenalty = visited > 0 ? 0.6 : 0;
    const directionalBias = action === 1 || action === 2 ? 0.15 : 0;

    scores[action] = 1.5 - revisitPenalty + directionalBias;
  }

  return scores;
}

function localIndexForAction(action: Action, localSize: number, radius: number): number {
  switch (action) {
    case 0:
      return (radius - 1) * localSize + radius;
    case 1:
      return radius * localSize + (radius + 1);
    case 2:
      return (radius + 1) * localSize + radius;
    case 3:
      return radius * localSize + (radius - 1);
  }
}

export function formatDecision(decision: AgentDecision): string {
  return `${decision.source} -> ${ACTION_NAMES[decision.action]}`;
}
