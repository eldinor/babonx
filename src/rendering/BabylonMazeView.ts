import {
  ArcRotateCamera,
  Color3,
  Engine,
  HemisphericLight,
  Mesh,
  MeshBuilder,
  Scene,
  StandardMaterial,
  Vector3,
} from "@babylonjs/core";

import type { EpisodeState } from "../core/maze";

export class BabylonMazeView {
  private readonly engine: Engine;
  private readonly scene: Scene;
  private readonly camera: ArcRotateCamera;
  private readonly wallMaterial: StandardMaterial;
  private readonly floorMaterial: StandardMaterial;
  private readonly unknownMaterial: StandardMaterial;
  private readonly visitedMaterial: StandardMaterial;
  private readonly exitMaterial: StandardMaterial;
  private readonly agentMaterial: StandardMaterial;
  private wallMeshes: Mesh[] = [];
  private floorMeshes: Mesh[] = [];
  private agentMesh: Mesh;
  private exitMesh: Mesh;

  public constructor(canvas: HTMLCanvasElement) {
    this.engine = new Engine(canvas, true, { preserveDrawingBuffer: true, stencil: true });
    this.scene = new Scene(this.engine);
    this.scene.clearColor.set(0.03, 0.05, 0.09, 1);

    this.camera = new ArcRotateCamera("camera", -Math.PI / 2, 1.0, 24, new Vector3(0, 0, 0), this.scene);
    this.camera.lowerRadiusLimit = 10;
    this.camera.upperRadiusLimit = 60;
    this.camera.wheelDeltaPercentage = 0.02;
    this.camera.attachControl(canvas, true);

    const light = new HemisphericLight("light", new Vector3(0, 1, 0), this.scene);
    light.intensity = 0.95;
    light.groundColor = new Color3(0.06, 0.08, 0.11);

    this.wallMaterial = createMaterial(this.scene, "wall", "#5fa8ff", "#284771");
    this.floorMaterial = createMaterial(this.scene, "floor", "#15253f", "#0d1728");
    this.unknownMaterial = createMaterial(this.scene, "unknown", "#070c14", "#05080f");
    this.visitedMaterial = createMaterial(this.scene, "visited", "#214f7d", "#17344f");
    this.exitMaterial = createMaterial(this.scene, "exit", "#35d49f", "#1b7a60");
    this.agentMaterial = createMaterial(this.scene, "agent", "#f6c453", "#b67f21");

    this.agentMesh = MeshBuilder.CreateSphere("agent", { diameter: 0.6 }, this.scene);
    this.agentMesh.material = this.agentMaterial;
    this.agentMesh.position.y = 0.55;

    this.exitMesh = MeshBuilder.CreateCylinder("exit", { diameter: 0.9, height: 0.15, tessellation: 24 }, this.scene);
    this.exitMesh.material = this.exitMaterial;
    this.exitMesh.position.y = 0.08;

    this.engine.runRenderLoop(() => {
      this.scene.render();
    });

    window.addEventListener("resize", this.handleResize);
  }

  public render(state: EpisodeState): void {
    this.clearMazeMeshes();
    this.buildMazeMeshes(state);

    this.agentMesh.position.x = state.agent.position.x;
    this.agentMesh.position.z = state.agent.position.y;

    this.exitMesh.position.x = state.maze.exit.x;
    this.exitMesh.position.z = state.maze.exit.y;

    const centerX = (state.maze.width - 1) / 2;
    const centerY = (state.maze.height - 1) / 2;
    this.camera.target = new Vector3(centerX, 0, centerY);
    this.camera.radius = Math.max(state.maze.width, state.maze.height) * 1.25;
  }

  public dispose(): void {
    window.removeEventListener("resize", this.handleResize);
    this.clearMazeMeshes();
    this.agentMesh.dispose();
    this.exitMesh.dispose();
    this.scene.dispose();
    this.engine.dispose();
  }

  private readonly handleResize = (): void => {
    this.engine.resize();
  };

  private buildMazeMeshes(state: EpisodeState): void {
    for (let y = 0; y < state.maze.height; y += 1) {
      for (let x = 0; x < state.maze.width; x += 1) {
        const explored = state.knowledge.explored[y][x] === 1;
        const wallKnown = explored && state.knowledge.walls[y][x] === 1;
        const visited = state.knowledge.visited[y][x] > 0;

        const floor = MeshBuilder.CreateGround(`floor-${x}-${y}`, { width: 1, height: 1 }, this.scene);
        floor.position.x = x;
        floor.position.z = y;
        floor.material = !explored
          ? this.unknownMaterial
          : visited
            ? this.visitedMaterial
            : this.floorMaterial;
        this.floorMeshes.push(floor);

        if (wallKnown) {
          const wall = MeshBuilder.CreateBox(`wall-${x}-${y}`, { width: 1, depth: 1, height: 1.1 }, this.scene);
          wall.position = new Vector3(x, 0.55, y);
          wall.material = this.wallMaterial;
          this.wallMeshes.push(wall);
        }
      }
    }
  }

  private clearMazeMeshes(): void {
    for (const mesh of this.floorMeshes) {
      mesh.dispose();
    }

    for (const mesh of this.wallMeshes) {
      mesh.dispose();
    }

    this.floorMeshes = [];
    this.wallMeshes = [];
  }
}

function createMaterial(scene: Scene, name: string, diffuseHex: string, emissiveHex: string): StandardMaterial {
  const material = new StandardMaterial(name, scene);
  material.diffuseColor = Color3.FromHexString(diffuseHex);
  material.emissiveColor = Color3.FromHexString(emissiveHex).scale(0.45);
  material.specularColor = Color3.Black();
  return material;
}
