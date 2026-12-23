import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { existsSync, readdirSync, statSync } from "node:fs";
import net from "node:net";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const uiRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

function newestMtime(target) {
  const stats = statSync(target);
  if (!stats.isDirectory()) return stats.mtimeMs;
  let newest = stats.mtimeMs;
  for (const entry of readdirSync(target)) {
    newest = Math.max(newest, newestMtime(path.join(target, entry)));
  }
  return newest;
}

function productionEnv(extra = {}) {
  const env = { ...process.env, ...extra, NODE_ENV: "production" };
  delete env.CURSOR_AGENT;
  return env;
}

function ensureProductionBuild() {
  const buildId = path.join(uiRoot, ".next/BUILD_ID");
  const sources = [
    path.join(uiRoot, "src"),
    path.join(uiRoot, "package.json"),
    path.join(uiRoot, "next.config.ts"),
    path.join(uiRoot, "next.config.mjs"),
    path.join(uiRoot, "next.config.js"),
  ].filter((target) => existsSync(target));
  const stale =
    !existsSync(buildId) ||
    sources.some((target) => newestMtime(target) > statSync(buildId).mtimeMs);
  if (!stale) return;
  const result = spawnSync("pnpm", ["build"], {
    cwd: uiRoot,
    env: productionEnv(),
    stdio: "inherit",
  });
  if (result.status !== 0) {
    throw new Error("pnpm build failed before HTTP auth tests");
  }
}

function freePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      if (!address || typeof address === "string") {
        server.close();
        reject(new Error("could not allocate a port"));
        return;
      }
      const { port } = address;
      server.close((error) => (error ? reject(error) : resolve(port)));
    });
    server.on("error", reject);
  });
}

async function waitForLogin(baseUrl, timeoutMs = 30000) {
  const deadline = Date.now() + timeoutMs;
  let lastError;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(`${baseUrl}/login`, { redirect: "manual" });
      if (response.ok) return;
      lastError = new Error(`login status ${response.status}`);
    } catch (error) {
      lastError = error;
    }
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  throw lastError ?? new Error("login did not become ready");
}

async function withProductionServer(env, run) {
  ensureProductionBuild();
  const port = await freePort();
  const child = spawn(
    "pnpm",
    ["exec", "next", "start", "-H", "127.0.0.1", "-p", String(port)],
    {
      cwd: uiRoot,
      env: productionEnv({ ...env, PORT: String(port) }),
      stdio: ["ignore", "pipe", "pipe"],
    },
  );
  let output = "";
  child.stdout.on("data", (chunk) => {
    output += chunk;
  });
  child.stderr.on("data", (chunk) => {
    output += chunk;
  });
  const baseUrl = `http://127.0.0.1:${port}`;
  try {
    await waitForLogin(baseUrl);
    await run(baseUrl);
  } catch (error) {
    throw new Error(
      `${error instanceof Error ? error.message : error}\n${output}`,
    );
  } finally {
    child.kill("SIGTERM");
    await new Promise((resolve) => child.once("exit", resolve));
  }
}

function assertUnauthorized(response) {
  assert.equal(response.status, 401);
  assert.equal(response.headers.get("cache-control"), "no-store");
}

test("unauthenticated /api GET and POST return 401 when auth env is missing", async () => {
  await withProductionServer(
    {
      AUTH_SECRET: "",
      AUTH_GOOGLE_ID: "",
      AUTH_GOOGLE_SECRET: "",
      AUTH_URL: "",
      E2E_TEST_AUTH: "",
    },
    async (baseUrl) => {
      assertUnauthorized(await fetch(`${baseUrl}/api/info`));
      assertUnauthorized(
        await fetch(`${baseUrl}/api/info`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: "{}",
        }),
      );
    },
  );
});

test("unauthenticated /api GET and POST return 401 when auth env is set", async () => {
  await withProductionServer(
    {
      AUTH_SECRET: "test-auth-secret-not-for-production-use",
      AUTH_GOOGLE_ID: "test-google-id",
      AUTH_GOOGLE_SECRET: "test-google-secret",
      AUTH_URL: "http://127.0.0.1",
      AUTH_TRUST_HOST: "true",
      E2E_TEST_AUTH: "",
    },
    async (baseUrl) => {
      assertUnauthorized(await fetch(`${baseUrl}/api/info`));
      assertUnauthorized(
        await fetch(`${baseUrl}/api/threads`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: "{}",
        }),
      );
    },
  );
});

test("unsigned / redirects to /login", async () => {
  await withProductionServer(
    {
      AUTH_SECRET: "test-auth-secret-not-for-production-use",
      AUTH_GOOGLE_ID: "test-google-id",
      AUTH_GOOGLE_SECRET: "test-google-secret",
      AUTH_URL: "http://127.0.0.1",
      AUTH_TRUST_HOST: "true",
    },
    async (baseUrl) => {
      const response = await fetch(`${baseUrl}/`, { redirect: "manual" });
      assert.equal(response.status, 307);
      assert.equal(
        new URL(response.headers.get("location"), baseUrl).pathname,
        "/login",
      );
    },
  );
});

test("unsigned / redirects to /login when auth env is missing", async () => {
  await withProductionServer(
    {
      AUTH_SECRET: "",
      AUTH_GOOGLE_ID: "",
      AUTH_GOOGLE_SECRET: "",
      AUTH_URL: "",
    },
    async (baseUrl) => {
      const response = await fetch(`${baseUrl}/`, { redirect: "manual" });
      assert.equal(response.status, 307);
      assert.equal(
        new URL(response.headers.get("location"), baseUrl).pathname,
        "/login",
      );
    },
  );
});
