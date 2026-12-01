import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./styles.css";

// No StrictMode: its double-mounted effects would lease and release work-queue images twice.
createRoot(document.getElementById("root")!).render(<App />);
