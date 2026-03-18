import type { Action } from "../maze";

export interface Experience {
  state: Float32Array;
  action: Action;
  reward: number;
  nextState: Float32Array;
  done: boolean;
  validActions: Action[];
  nextValidActions: Action[];
}

export class ReplayBuffer {
  private readonly items: Experience[] = [];

  public constructor(private readonly capacity: number) {}

  public push(item: Experience): void {
    if (this.items.length === this.capacity) {
      this.items.shift();
    }

    this.items.push(item);
  }

  public sample(batchSize: number): Experience[] {
    const sampleSize = Math.min(batchSize, this.items.length);
    const indices = shuffleIndices(this.items.length).slice(0, sampleSize);
    return indices.map((index) => this.items[index]);
  }

  public size(): number {
    return this.items.length;
  }
}

function shuffleIndices(length: number): number[] {
  const indices = Array.from({ length }, (_, index) => index);

  for (let index = indices.length - 1; index > 0; index -= 1) {
    const swapIndex = Math.floor(Math.random() * (index + 1));
    const temp = indices[index];
    indices[index] = indices[swapIndex];
    indices[swapIndex] = temp;
  }

  return indices;
}
