import * as ort from "onnxruntime-web";

import type { ObservationSample } from "../maze";
import { toOrtFeeds } from "../maze";
import type { AgentDecision, MazePolicyAgent } from "./types";

const OUTPUT_NAMES = ["up", "right", "down", "left"] as const;

export class OnnxMazeAgent implements MazePolicyAgent {
  public readonly id = "onnx";
  private sessionPromise: Promise<ort.InferenceSession> | null = null;

  public async decide(observation: ObservationSample): Promise<AgentDecision> {
    try {
      const session = await this.loadSession();
      const feeds = {
        local_input: new ort.Tensor("float32", observation.input.localTensor, observation.input.localShape),
        global_input: new ort.Tensor("float32", observation.input.globalTensor, observation.input.globalShape),
        scalar_input: new ort.Tensor("float32", observation.input.scalarTensor, observation.input.scalarShape),
      };
      const results = await session.run(feeds);
      const output = this.extractPolicyOutput(results);
      const action = pickBestValidAction(output, observation.validActions);

      return {
        action,
        logits: output,
        source: "onnx",
      };
    } catch {
      const fallback = fallbackLogits(observation.validActions);
      const action = pickBestValidAction(fallback, observation.validActions);

      return {
        action,
        logits: fallback,
        source: "onnx",
      };
    }
  }

  public async dispose(): Promise<void> {
    this.sessionPromise = null;
  }

  private async loadSession(): Promise<ort.InferenceSession> {
    if (!this.sessionPromise) {
      this.sessionPromise = ort.InferenceSession.create("/models/maze-agent.onnx", {
        executionProviders: ["wasm"],
      });
    }

    return this.sessionPromise;
  }

  private extractPolicyOutput(results: Record<string, ort.Tensor>): number[] {
    for (const name of ["action_logits", "policy", "output"]) {
      const candidate = results[name];

      if (candidate && "data" in candidate) {
        return Array.from(candidate.data as Float32Array);
      }
    }

    throw new Error("No supported ONNX output was found");
  }
}

function pickBestValidAction(logits: number[], validActions: number[]): 0 | 1 | 2 | 3 {
  const sorted = validActions
    .map((action) => ({ action, score: logits[action] ?? Number.NEGATIVE_INFINITY }))
    .sort((left, right) => right.score - left.score);

  return (sorted[0]?.action ?? 0) as 0 | 1 | 2 | 3;
}

function fallbackLogits(validActions: number[]): number[] {
  return OUTPUT_NAMES.map((_, index) => (validActions.includes(index) ? 0.25 : -10));
}

export function describeFeeds(observation: ObservationSample): string {
  const feeds = toOrtFeeds(observation.input);

  return [
    `local_input: ${observation.input.localShape.join("x")} (${feeds.local_input.length} values)`,
    `global_input: ${observation.input.globalShape.join("x")} (${feeds.global_input.length} values)`,
    `scalar_input: ${observation.input.scalarShape.join("x")} (${feeds.scalar_input.length} values)`,
  ].join("\n");
}
