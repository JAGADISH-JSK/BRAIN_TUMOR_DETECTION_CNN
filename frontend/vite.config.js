import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const proxy = Object.fromEntries(["/health", "/predict", "/samples"].map(route =>
  [route, "http://127.0.0.1:5000"]));
export default defineConfig({ plugins: [react()], server: { proxy }, preview: { proxy } });
