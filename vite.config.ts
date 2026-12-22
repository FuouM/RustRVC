import { defineConfig } from "vite";
import solid from "@solidjs/vite-plugin";
import { soulwindow } from "soulwindow/vite";
import { SOULWINDOW_OPTIONS } from "./src/soulwindow-options.ts";

const host = process.env.TAURI_DEV_HOST;

export default defineConfig({
  clearScreen: false,
  plugins: [solid(), soulwindow(SOULWINDOW_OPTIONS)],
  server: {
    host: host || "localhost",
    port: 1422,
    strictPort: true,
    hmr: host ? { protocol: "ws", host, port: 1422 } : undefined,
    watch: {
      ignored: ["**/src-tauri/**", "**/crates/**", "**/target/**", "**/models/**", "**/converter/**", "**/infer/**", "**/train/**", "**/tools/**"],
    },
  },
  build: {
    target: "es2020",
    outDir: "dist",
  },
});
