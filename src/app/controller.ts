import { HeuristicMazeAgent, OnnxMazeAgent, describeFeeds, formatDecision, type MazePolicyAgent } from "../core/agents";
import { generateMaze, MazeSimulation, type Action, type ObservationSample } from "../core/maze";
import { BrowserDqnAgent, flattenObservation } from "../core/training";
import { BabylonMazeView } from "../rendering/BabylonMazeView";
import type { AppShell } from "./shell";

type AgentKind = "heuristic" | "dqn" | "onnx";

export class MazeGameController {
  private readonly view: BabylonMazeView;
  private readonly agents: Record<Exclude<AgentKind, "dqn">, MazePolicyAgent>;
  private dqnAgent: BrowserDqnAgent | null = null;
  private simulation: MazeSimulation | null = null;
  private autoRunHandle: number | null = null;
  private trainingCancelled = false;
  private trainingEpisode = 0;
  private lastReward = 0;
  private lastLoss: number | null = null;
  private lastEpsilon = 1;

  public constructor(private readonly shell: AppShell) {
    this.view = new BabylonMazeView(shell.canvas);
    this.agents = {
      heuristic: new HeuristicMazeAgent(),
      onnx: new OnnxMazeAgent(),
    };
  }

  public start(): void {
    this.attachEvents();
    this.createNewMaze();
  }

  private attachEvents(): void {
    this.shell.newMazeButton.addEventListener("click", () => {
      this.stopAutoRun();
      this.createNewMaze();
    });

    this.shell.stepButton.addEventListener("click", () => {
      void this.runSingleStep();
    });

    this.shell.autoButton.addEventListener("click", () => {
      if (this.autoRunHandle !== null) {
        this.stopAutoRun();
      } else {
        void this.startAutoRun();
      }
    });

    this.shell.trainButton.addEventListener("click", () => {
      void this.trainEpisodes(25);
    });

    this.shell.stopTrainingButton.addEventListener("click", () => {
      this.trainingCancelled = true;
      this.updateUI("Training stop requested. Finishing the current step.", "idle");
    });

    this.shell.saveModelButton.addEventListener("click", () => {
      void this.saveDqnModel();
    });

    this.shell.loadModelButton.addEventListener("click", () => {
      void this.loadDqnModel();
    });

    window.addEventListener("beforeunload", () => {
      this.dispose();
    });
  }

  private createNewMaze(): void {
    const maze = generateMaze({ width: 15, height: 15 });
    this.simulation = new MazeSimulation(maze, {
      localWindowSize: 5,
      visionRadius: 2,
      maxSteps: maze.width * maze.height * 3,
    });
    this.ensureDqnAgent();

    this.updateUI("New maze generated. The agent only knows the cells it has explored.", "idle");
    this.renderCurrentState();
  }

  private async runSingleStep(): Promise<void> {
    if (!this.simulation) {
      return;
    }

    const snapshot = this.simulation.getSnapshot();

    if (snapshot.episode.done) {
      this.updateStatusFromEpisode(snapshot.episode.done, snapshot.episode.success);
      return;
    }

    const selectedAgent = this.getSelectedAgent();
    const decision =
      selectedAgent === "dqn"
        ? this.decideWithDqn(snapshot.observation)
        : await this.agents[selectedAgent].decide(snapshot.observation);
    const next = this.simulation.step(decision.action as Action);
    this.lastReward = next.transition.reward;

    this.shell.logitsText.textContent = [
      `Decision: ${formatDecision(decision)}`,
      `Valid moves: ${snapshot.observation.validActions.join(", ") || "none"}`,
      `Scores: ${decision.logits.map((value, index) => `${index}:${value.toFixed(3)}`).join(" | ")}`,
      `Transition: reward=${next.transition.reward.toFixed(2)} | exitKnown=${next.transition.exitWasKnown || next.transition.discoveredExit ? "yes" : "no"} | closer=${next.transition.movedCloserToKnownExit ? "yes" : "no"} | farther=${next.transition.movedFartherFromKnownExit ? "yes" : "no"} | reverse=${next.transition.reversedMove ? "yes" : "no"}`,
      selectedAgent === "onnx"
        ? describeFeeds(snapshot.observation)
        : selectedAgent === "dqn"
          ? `Inference: browser DQN over flattened memory vector`
          : "Inference: heuristic scores from explored-memory tensors",
    ].join("\n");

    this.renderSnapshot(next);
    this.updateStatusFromEpisode(next.episode.done, next.episode.success);
  }

  private async startAutoRun(): Promise<void> {
    this.shell.autoButton.textContent = "Stop";
    this.updateUI("Auto run active. Watching the agent build memory over time.", "idle");

    const tick = async (): Promise<void> => {
      if (this.autoRunHandle === null) {
        return;
      }

      await this.runSingleStep();

      const snapshot = this.simulation?.getSnapshot();
      if (!snapshot || snapshot.episode.done) {
        this.stopAutoRun();
        return;
      }

      this.autoRunHandle = window.setTimeout(() => {
        void tick();
      }, 220);
    };

    this.autoRunHandle = window.setTimeout(() => {
      void tick();
    }, 0);
  }

  private stopAutoRun(): void {
    if (this.autoRunHandle !== null) {
      window.clearTimeout(this.autoRunHandle);
      this.autoRunHandle = null;
    }

    this.shell.autoButton.textContent = "Auto run";
  }

  private renderCurrentState(): void {
    const snapshot = this.simulation?.getSnapshot();

    if (!snapshot) {
      return;
    }

    this.renderSnapshot(snapshot);
  }

  private renderSnapshot(snapshot: ReturnType<MazeSimulation["getSnapshot"]>): void {
    this.view.render(snapshot.episode);

    const exploredCount = snapshot.episode.knowledge.explored.flat().filter(Boolean).length;
    const totalCells = snapshot.episode.maze.width * snapshot.episode.maze.height;

    this.shell.widthValue.textContent = String(snapshot.episode.maze.width);
    this.shell.heightValue.textContent = String(snapshot.episode.maze.height);
    this.shell.stepsValue.textContent = String(snapshot.episode.agent.steps);
    this.shell.exploredValue.textContent = `${Math.round((exploredCount / totalCells) * 100)}%`;
    this.shell.validMovesValue.textContent = String(snapshot.observation.validActions.length);
    this.shell.episodeValue.textContent = String(this.trainingEpisode);
    this.shell.rewardValue.textContent = this.lastReward.toFixed(2);
    this.shell.epsilonValue.textContent = this.lastEpsilon.toFixed(3);
    this.shell.lossValue.textContent = this.lastLoss === null ? "-" : this.lastLoss.toFixed(4);

    this.shell.summaryText.textContent = [
      `Agent position: (${snapshot.episode.agent.position.x}, ${snapshot.episode.agent.position.y})`,
      `Exit position: (${snapshot.episode.maze.exit.x}, ${snapshot.episode.maze.exit.y})`,
      `Exit known: ${snapshot.episode.knowledge.explored[snapshot.episode.maze.exit.y][snapshot.episode.maze.exit.x] === 1 ? "yes" : "no"}.`,
      `Visited cells are tinted brighter; unknown cells stay dark.`,
    ].join(" ");
  }

  private updateUI(message: string, kind: "idle" | "success" | "fail"): void {
    this.shell.statusText.textContent = message;
    this.shell.statusDot.className = "status-dot";

    if (kind === "success") {
      this.shell.statusDot.classList.add("success");
    } else if (kind === "fail") {
      this.shell.statusDot.classList.add("fail");
    }
  }

  private updateStatusFromEpisode(done: boolean, success: boolean): void {
    if (!done) {
      this.updateUI("Episode running. Unknown cells are still hidden from the agent.", "idle");
      return;
    }

    if (success) {
      this.updateUI("The agent found the exit.", "success");
      return;
    }

    this.updateUI("The run ended before the agent escaped.", "fail");
  }

  private getSelectedAgent(): AgentKind {
    if (this.shell.agentSelect.value === "onnx") {
      return "onnx";
    }

    if (this.shell.agentSelect.value === "dqn") {
      return "dqn";
    }

    return "heuristic";
  }

  private ensureDqnAgent(): void {
    if (this.dqnAgent || !this.simulation) {
      return;
    }

    const snapshot = this.simulation.getSnapshot();
    const inputSize = flattenObservation(snapshot.observation).length;
    this.dqnAgent = new BrowserDqnAgent(inputSize, {
      gamma: 0.96,
      epsilonStart: 1,
      epsilonMin: 0.08,
      epsilonDecay: 0.995,
      learningRate: 0.001,
      batchSize: 32,
      replayCapacity: 5000,
      trainStartSize: 128,
      targetSyncInterval: 50,
    });
  }

  private decideWithDqn(observation: ObservationSample) {
    this.ensureDqnAgent();

    if (!this.dqnAgent) {
      return {
        action: 0 as Action,
        logits: [0, 0, 0, 0],
        source: "dqn" as const,
      };
    }

    const decision = this.dqnAgent.decide(flattenObservation(observation), observation.validActions);
    this.lastEpsilon = decision.epsilon;

    return {
      action: decision.action,
      logits: decision.qValues,
      source: "dqn" as const,
    };
  }

  private async trainEpisodes(totalEpisodes: number): Promise<void> {
    this.ensureDqnAgent();
    if (!this.dqnAgent) {
      return;
    }

    this.stopAutoRun();
    this.trainingCancelled = false;
    this.updateUI(`Training for ${totalEpisodes} episodes in the browser.`, "idle");

    for (let episodeIndex = 0; episodeIndex < totalEpisodes; episodeIndex += 1) {
      if (this.trainingCancelled) {
        break;
      }

      const maze = generateMaze({ width: 15, height: 15 });
      this.simulation = new MazeSimulation(maze, {
        localWindowSize: 5,
        visionRadius: 2,
        maxSteps: maze.width * maze.height * 3,
      });

      let snapshot = this.simulation.getSnapshot();
      let episodeReward = 0;

      while (!snapshot.episode.done && !this.trainingCancelled) {
        const stateVector = flattenObservation(snapshot.observation);
        const decision = this.dqnAgent.decide(stateVector, snapshot.observation.validActions);
        const next = this.simulation.step(decision.action);
        const nextStateVector = flattenObservation(next.observation);

        this.dqnAgent.remember({
          state: stateVector,
          action: decision.action,
          reward: next.transition.reward,
          nextState: nextStateVector,
          done: next.episode.done,
          validActions: snapshot.observation.validActions,
          nextValidActions: next.observation.validActions,
        });

        const metrics = await this.dqnAgent.trainBatch();
        this.lastLoss = metrics.loss;
        this.lastEpsilon = metrics.epsilon;
        this.lastReward = next.transition.reward;
        episodeReward += next.transition.reward;
        snapshot = next;
      }

      this.trainingEpisode += 1;
      this.lastReward = episodeReward;
      this.renderSnapshot(snapshot);
      this.shell.logitsText.textContent = [
        `Training episode ${this.trainingEpisode}`,
        `Total reward: ${episodeReward.toFixed(2)}`,
        `Solved: ${snapshot.episode.success ? "yes" : "no"}`,
        `Exit known at end: ${snapshot.episode.knowledge.explored[snapshot.episode.maze.exit.y][snapshot.episode.maze.exit.x] === 1 ? "yes" : "no"}`,
        `Epsilon: ${this.lastEpsilon.toFixed(3)}`,
        `Loss: ${this.lastLoss === null ? "-" : this.lastLoss.toFixed(4)}`,
      ].join("\n");

      await waitForPaint();
    }

    if (this.trainingCancelled) {
      this.updateUI("Training stopped. Current DQN weights are kept in memory.", "idle");
    } else {
      this.updateUI("Training batch complete. You can switch the agent to Browser DQN and test it.", "success");
    }
  }

  private async saveDqnModel(): Promise<void> {
    this.ensureDqnAgent();
    if (!this.dqnAgent) {
      return;
    }

    await this.dqnAgent.save();
    this.updateUI("Saved the DQN model into browser storage.", "success");
  }

  private async loadDqnModel(): Promise<void> {
    this.ensureDqnAgent();
    if (!this.dqnAgent) {
      return;
    }

    try {
      await this.dqnAgent.load();
      this.updateUI("Loaded the DQN model from browser storage.", "success");
    } catch {
      this.updateUI("No saved DQN model was found in browser storage.", "fail");
    }
  }

  private dispose(): void {
    this.stopAutoRun();
    this.view.dispose();
    this.dqnAgent?.dispose();

    for (const agent of Object.values(this.agents)) {
      void agent.dispose?.();
    }
  }
}

function waitForPaint(): Promise<void> {
  return new Promise((resolve) => {
    window.setTimeout(resolve, 0);
  });
}
