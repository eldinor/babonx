export interface AppShell {
  root: HTMLElement;
  canvas: HTMLCanvasElement;
  statusText: HTMLElement;
  statusDot: HTMLElement;
  summaryText: HTMLElement;
  logitsText: HTMLElement;
  agentSelect: HTMLSelectElement;
  newMazeButton: HTMLButtonElement;
  stepButton: HTMLButtonElement;
  autoButton: HTMLButtonElement;
  trainButton: HTMLButtonElement;
  stopTrainingButton: HTMLButtonElement;
  saveModelButton: HTMLButtonElement;
  loadModelButton: HTMLButtonElement;
  widthValue: HTMLElement;
  heightValue: HTMLElement;
  stepsValue: HTMLElement;
  exploredValue: HTMLElement;
  validMovesValue: HTMLElement;
  episodeValue: HTMLElement;
  rewardValue: HTMLElement;
  epsilonValue: HTMLElement;
  lossValue: HTMLElement;
}

export function createAppShell(): AppShell {
  const root = document.createElement("div");
  root.className = "app-shell";

  root.innerHTML = `
    <aside class="sidebar">
      <section>
        <p class="eyebrow">Babylon.js + Browser RL</p>
        <h1 class="title">Maze Lab</h1>
        <p class="lead">
          A minimal playground for partially observable maze navigation with explicit memory.
        </p>
      </section>

      <section class="panel">
        <h2>Run Controls</h2>
        <div class="controls">
          <label>
            <div class="meta">Agent</div>
            <select data-role="agent-select">
              <option value="heuristic">Heuristic explorer</option>
              <option value="dqn">Browser DQN</option>
              <option value="onnx">ONNX policy stub</option>
            </select>
          </label>
          <div class="button-row">
            <button class="primary" data-role="new-maze">New maze</button>
            <button data-role="step">Step once</button>
          </div>
          <button data-role="auto">Auto run</button>
          <div class="button-row">
            <button class="primary" data-role="train">Train 25 episodes</button>
            <button data-role="stop-training">Stop training</button>
          </div>
          <div class="button-row">
            <button data-role="save-model">Save DQN</button>
            <button data-role="load-model">Load DQN</button>
          </div>
          <div class="status">
            <span class="status-dot" data-role="status-dot"></span>
            <span data-role="status-text">Ready to generate a maze.</span>
          </div>
        </div>
      </section>

      <section class="panel">
        <h2>Episode</h2>
        <div class="stats">
          <div class="stat-card">
            <strong>Maze</strong>
            <span data-role="width-value">0</span>
            <span>x</span>
            <span data-role="height-value">0</span>
          </div>
          <div class="stat-card">
            <strong>Steps</strong>
            <span data-role="steps-value">0</span>
          </div>
          <div class="stat-card">
            <strong>Explored</strong>
            <span data-role="explored-value">0%</span>
          </div>
          <div class="stat-card">
            <strong>Valid Moves</strong>
            <span data-role="valid-moves-value">0</span>
          </div>
          <div class="stat-card">
            <strong>Episode</strong>
            <span data-role="episode-value">0</span>
          </div>
          <div class="stat-card">
            <strong>Reward</strong>
            <span data-role="reward-value">0.00</span>
          </div>
          <div class="stat-card">
            <strong>Epsilon</strong>
            <span data-role="epsilon-value">1.000</span>
          </div>
          <div class="stat-card">
            <strong>Loss</strong>
            <span data-role="loss-value">-</span>
          </div>
        </div>
      </section>

      <section class="panel">
        <h2>How It Works</h2>
        <p class="meta" data-role="summary-text">
          The agent sees only a local window, while the app maintains explored and visited memory maps.
        </p>
      </section>
    </aside>

    <main class="canvas-wrap">
      <canvas class="viewport" data-role="canvas"></canvas>
      <div class="overlay">
        <h3>Policy Output</h3>
        <pre data-role="logits-text">No inference yet.</pre>
      </div>
    </main>
  `;

  return {
    root,
    canvas: query<HTMLCanvasElement>(root, "[data-role='canvas']"),
    statusText: query(root, "[data-role='status-text']"),
    statusDot: query(root, "[data-role='status-dot']"),
    summaryText: query(root, "[data-role='summary-text']"),
    logitsText: query(root, "[data-role='logits-text']"),
    agentSelect: query<HTMLSelectElement>(root, "[data-role='agent-select']"),
    newMazeButton: query<HTMLButtonElement>(root, "[data-role='new-maze']"),
    stepButton: query<HTMLButtonElement>(root, "[data-role='step']"),
    autoButton: query<HTMLButtonElement>(root, "[data-role='auto']"),
    trainButton: query<HTMLButtonElement>(root, "[data-role='train']"),
    stopTrainingButton: query<HTMLButtonElement>(root, "[data-role='stop-training']"),
    saveModelButton: query<HTMLButtonElement>(root, "[data-role='save-model']"),
    loadModelButton: query<HTMLButtonElement>(root, "[data-role='load-model']"),
    widthValue: query(root, "[data-role='width-value']"),
    heightValue: query(root, "[data-role='height-value']"),
    stepsValue: query(root, "[data-role='steps-value']"),
    exploredValue: query(root, "[data-role='explored-value']"),
    validMovesValue: query(root, "[data-role='valid-moves-value']"),
    episodeValue: query(root, "[data-role='episode-value']"),
    rewardValue: query(root, "[data-role='reward-value']"),
    epsilonValue: query(root, "[data-role='epsilon-value']"),
    lossValue: query(root, "[data-role='loss-value']"),
  };
}

function query<T extends HTMLElement>(root: HTMLElement, selector: string): T {
  const element = root.querySelector<T>(selector);

  if (!element) {
    throw new Error(`Missing required UI element for selector: ${selector}`);
  }

  return element;
}
