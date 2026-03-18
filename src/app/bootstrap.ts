import { MazeGameController } from "./controller";
import { createAppShell } from "./shell";

export function runApp(root: HTMLDivElement): void {
  const shell = createAppShell();
  root.append(shell.root);

  const controller = new MazeGameController(shell);
  controller.start();
}
