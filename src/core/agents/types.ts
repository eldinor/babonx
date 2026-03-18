import type { Action, ObservationSample } from "../maze";

export interface AgentDecision {
  action: Action;
  logits: number[];
  source: "heuristic" | "dqn" | "onnx";
}

export interface MazePolicyAgent {
  readonly id: "heuristic" | "onnx";
  decide(observation: ObservationSample): Promise<AgentDecision>;
  dispose?(): Promise<void>;
}
