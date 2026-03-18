import "./style.css";

import { runApp } from "./app/bootstrap";

const root = document.querySelector<HTMLDivElement>("#app");

if (!root) {
  throw new Error("App root element was not found");
}

runApp(root);
