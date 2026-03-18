import * as tf from "@tensorflow/tfjs";

import type { Action } from "../maze";
import { ReplayBuffer, type Experience } from "./replay-buffer";

export interface DqnConfig {
  gamma: number;
  epsilonStart: number;
  epsilonMin: number;
  epsilonDecay: number;
  learningRate: number;
  batchSize: number;
  replayCapacity: number;
  trainStartSize: number;
  targetSyncInterval: number;
}

export interface DqnDecision {
  action: Action;
  qValues: number[];
  epsilon: number;
  exploratory: boolean;
}

export interface TrainingMetrics {
  loss: number | null;
  epsilon: number;
  bufferSize: number;
  trainSteps: number;
}

export class BrowserDqnAgent {
  private readonly replayBuffer: ReplayBuffer;
  private readonly onlineNetwork: tf.Sequential;
  private readonly targetNetwork: tf.Sequential;
  private readonly optimizer: tf.Optimizer;
  private epsilon: number;
  private trainSteps = 0;

  public constructor(
    private readonly inputSize: number,
    private readonly config: DqnConfig,
  ) {
    this.replayBuffer = new ReplayBuffer(config.replayCapacity);
    this.onlineNetwork = createNetwork(inputSize);
    this.targetNetwork = createNetwork(inputSize);
    this.targetNetwork.setWeights(this.onlineNetwork.getWeights());
    this.optimizer = tf.train.adam(config.learningRate);
    this.epsilon = config.epsilonStart;
  }

  public decide(state: Float32Array, validActions: Action[]): DqnDecision {
    const qValues = this.predict(state);
    const previousAction = extractPreviousAction(state);
    const exploratory = Math.random() < this.epsilon;
    const action = exploratory
      ? pickRandomValidAction(validActions, previousAction)
      : pickBestValidAction(qValues, validActions, previousAction);

    return {
      action,
      qValues,
      epsilon: this.epsilon,
      exploratory,
    };
  }

  public remember(experience: Experience): void {
    this.replayBuffer.push(experience);
  }

  public async trainBatch(): Promise<TrainingMetrics> {
    if (this.replayBuffer.size() < this.config.trainStartSize) {
      return {
        loss: null,
        epsilon: this.epsilon,
        bufferSize: this.replayBuffer.size(),
        trainSteps: this.trainSteps,
      };
    }

    const batch = this.replayBuffer.sample(this.config.batchSize);
    const lossTensor = this.optimizer.minimize(() => {
      const states = tf.tensor2d(batch.map((item) => Array.from(item.state)), [batch.length, this.inputSize]);
      const nextStates = tf.tensor2d(batch.map((item) => Array.from(item.nextState)), [batch.length, this.inputSize]);
      const onlineQ = this.onlineNetwork.predict(states) as tf.Tensor2D;
      const nextQ = this.targetNetwork.predict(nextStates) as tf.Tensor2D;

      const targets = onlineQ.arraySync().map((row, index) => {
        const item = batch[index];
        const nextRow = nextQ.arraySync()[index];
        const maxNextQ = item.done ? 0 : maxValidQ(nextRow, item.nextValidActions);
        const updated = [...row];
        updated[item.action] = item.reward + this.config.gamma * maxNextQ;
        return updated;
      });

      const targetTensor = tf.tensor2d(targets, [batch.length, 4]);
      const loss = tf.losses.meanSquaredError(targetTensor, onlineQ).mean() as tf.Scalar;

      states.dispose();
      nextStates.dispose();
      nextQ.dispose();
      targetTensor.dispose();

      return loss;
    }, true);

    const loss = lossTensor ? (await lossTensor.data())[0] : null;
    lossTensor?.dispose();

    this.trainSteps += 1;
    if (this.trainSteps % this.config.targetSyncInterval === 0) {
      this.targetNetwork.setWeights(this.onlineNetwork.getWeights());
    }

    this.epsilon = Math.max(this.config.epsilonMin, this.epsilon * this.config.epsilonDecay);

    return {
      loss,
      epsilon: this.epsilon,
      bufferSize: this.replayBuffer.size(),
      trainSteps: this.trainSteps,
    };
  }

  public async save(slotName = "maze-dqn"): Promise<void> {
    await this.onlineNetwork.save(`localstorage://${slotName}`);
    this.targetNetwork.setWeights(this.onlineNetwork.getWeights());
  }

  public async load(slotName = "maze-dqn"): Promise<void> {
    const loaded = await tf.loadLayersModel(`localstorage://${slotName}`);
    this.onlineNetwork.setWeights(loaded.getWeights());
    this.targetNetwork.setWeights(loaded.getWeights());
    loaded.dispose();
  }

  public dispose(): void {
    this.onlineNetwork.dispose();
    this.targetNetwork.dispose();
    this.optimizer.dispose();
  }

  private predict(state: Float32Array): number[] {
    const stateTensor = tf.tensor2d([Array.from(state)], [1, this.inputSize]);
    const output = this.onlineNetwork.predict(stateTensor) as tf.Tensor2D;
    const qValues = Array.from(output.dataSync());
    stateTensor.dispose();
    output.dispose();
    return qValues;
  }
}

function createNetwork(inputSize: number): tf.Sequential {
  const model = tf.sequential();
  model.add(
    tf.layers.dense({
      inputShape: [inputSize],
      units: 128,
      activation: "relu",
    }),
  );
  model.add(tf.layers.dense({ units: 128, activation: "relu" }));
  model.add(tf.layers.dense({ units: 4, activation: "linear" }));
  return model;
}

function pickRandomValidAction(validActions: Action[], previousAction: Action | null): Action {
  const preferred =
    previousAction === null ? validActions : validActions.filter((action) => action !== getOppositeAction(previousAction));
  const pool = preferred.length > 0 ? preferred : validActions;

  return pool[Math.floor(Math.random() * pool.length)] ?? 0;
}

function pickBestValidAction(qValues: number[], validActions: Action[], previousAction: Action | null): Action {
  const best = validActions
    .map((action) => ({
      action,
      value:
        (qValues[action] ?? Number.NEGATIVE_INFINITY) -
        (previousAction !== null && action === getOppositeAction(previousAction) && validActions.length > 1 ? 0.05 : 0),
    }))
    .sort((left, right) => right.value - left.value)[0];

  return best?.action ?? 0;
}

function maxValidQ(qValues: number[], validActions: Action[]): number {
  let best = Number.NEGATIVE_INFINITY;

  for (const action of validActions) {
    best = Math.max(best, qValues[action] ?? Number.NEGATIVE_INFINITY);
  }

  return Number.isFinite(best) ? best : 0;
}

function extractPreviousAction(state: Float32Array): Action | null {
  const offset = state.length - 4;

  for (let index = 0; index < 4; index += 1) {
    if (state[offset + index] > 0.5) {
      return index as Action;
    }
  }

  return null;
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
