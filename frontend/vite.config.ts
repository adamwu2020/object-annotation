import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// API_PORT: port of the backend (uvicorn) to proxy /api to during `npm run dev`.
const apiPort = process.env.API_PORT ?? "8000";

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": `http://127.0.0.1:${apiPort}` } },
});
