import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "@playwright/test";

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "../..");
const venvPython = path.resolve(repoRoot, "venv/Scripts/python.exe");
const pythonBin = existsSync(venvPython) ? venvPython : "python";
const chromeExe = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const useLocalChrome = !process.env.CI && existsSync(chromeExe);

export default defineConfig({
  testDir: path.resolve(repoRoot, "tests/e2e"),
  timeout: 90_000,
  expect: {
    timeout: 15_000,
  },
  fullyParallel: false,
  retries: process.env.CI ? 1 : 0,
  workers: 1,
  reporter: "list",
  use: {
    baseURL: "http://127.0.0.1:5175",
    trace: "on-first-retry",
    ...(useLocalChrome
      ? {
          launchOptions: {
            executablePath: chromeExe,
          },
        }
      : {}),
  },
  webServer: [
    {
      command: `"${pythonBin}" -m uvicorn app.main:app --app-dir "${path.resolve(repoRoot, "apps/api")}" --host 127.0.0.1 --port 8010`,
      url: "http://127.0.0.1:8010/healthz",
      reuseExistingServer: false,
      timeout: 60_000,
      env: {
        ...process.env,
        ENV: "dev",
        DATABASE_URL: `sqlite:///${path.resolve(repoRoot, "storage/e2e_interviewx.db").replace(/\\/g, "/")}`,
        STORAGE_DIR: path.resolve(repoRoot, "storage/e2e_artifacts"),
        LLM_PROVIDER: "mock",
        LLM_MODE: "legacy",
        PRIVACY_MODE: "local",
        STT_PROVIDER: "local",
        CORS_ORIGINS: "http://127.0.0.1:5175,http://localhost:5175",
        JWT_SECRET: "e2e-test-jwt-secret-with-at-least-32-characters",
      },
    },
    {
      command: "npm run dev -- --host 127.0.0.1 --port 5175 --strictPort",
      cwd: here,
      url: "http://127.0.0.1:5175",
      reuseExistingServer: false,
      timeout: 60_000,
      env: {
        ...process.env,
        VITE_API_PROXY_TARGET: "http://127.0.0.1:8010",
      },
    },
  ],
});
