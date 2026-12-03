import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "test",
  timeout: 180_000,
  workers: 1, // one model in memory at a time
  use: { baseURL: "http://localhost:8123" },
  projects: [
    { name: "wasm", grepInvert: /@webgpu/ },
    // Real GPU: Chrome with WebGPU on, headed so macOS gives it a Metal adapter.
    { name: "webgpu", grep: /@webgpu/, use: { channel: "chrome", headless: false, launchOptions: { args: ["--enable-unsafe-webgpu"] } } },
  ],
  webServer: {
    command: "../../.venv/bin/python serve.py 8123",
    url: "http://localhost:8123/model.js",
    reuseExistingServer: true,
  },
});
