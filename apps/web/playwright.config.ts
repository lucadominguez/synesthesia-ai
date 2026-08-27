import { defineConfig, devices } from "@playwright/test";

const port = Number(process.env.SYNESTHESIA_E2E_PORT ?? "8010");
const baseURL = process.env.SYNESTHESIA_E2E_URL ?? `http://127.0.0.1:${port}`;

export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  expect: { timeout: 5_000 },
  fullyParallel: false,
  reporter: "line",
  use: {
    baseURL,
    trace: "retain-on-failure",
  },
  webServer: {
    command: `HOST=127.0.0.1 PORT=${port} make -C ../.. barebones`,
    url: `${baseURL}/healthz`,
    reuseExistingServer: true,
    timeout: 120_000,
  },
  projects: [
    {
      name: "desktop-chromium",
      use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 1000 } },
    },
    {
      name: "mobile-chromium",
      use: { ...devices["Pixel 7"] },
    },
  ],
});
