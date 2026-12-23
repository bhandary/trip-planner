/**
 * One user journey in a headless Chrome. Exits 0 only when the observables hold.
 *
 * node drive.mjs --feature <id> --ui URL --api URL --out DIR [--stub-log FILE]
 */
import { createRequire } from "node:module";
import { readdirSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

function loadChromium() {
  const pnpmRoot = fileURLToPath(new URL("../../../../ui/node_modules/.pnpm/", import.meta.url));
  const entry = readdirSync(pnpmRoot).find((name) => name.startsWith("playwright@"));
  if (!entry) {
    throw new Error("playwright is not installed. From ui/: pnpm install --frozen-lockfile");
  }
  const pkg = path.join(pnpmRoot, entry, "node_modules/playwright/package.json");
  return createRequire(pkg)("playwright").chromium;
}

const chromium = loadChromium();

const OPENING = "Trip from San Jose to Las Vegas, July 10 to July 20.";
const FOLLOW_UP = "driver age is 54. December 28 to January 3";
const ASSUMED = "assumed driver age 30 — tell me yours if different";
const AGE_54 = "Driver age 54 was taken from the request.";
const FACTS_JULY = "Resolved trip facts: dates 2027-07-10 to 2027-07-20.";
const FACTS_FOLLOW =
  "Resolved trip facts: dates 2026-12-28 to 2027-01-03; driver age 54.";
const GOOGLE =
  "https://www.google.com/travel/flights?q=Flights%20from%20SJC%20to%20LAS%20on%202027-07-10%20through%202027-07-20";
const KAYAK = "https://www.kayak.com/flights/SJC-LAS/2027-07-10/2027-07-20";
const GOOGLE_FOLLOW =
  "https://www.google.com/travel/flights?q=Flights%20from%20SJC%20to%20LAS%20on%202026-12-28%20through%202027-01-03";
const KAYAK_FOLLOW = "https://www.kayak.com/flights/SJC-LAS/2026-12-28/2027-01-03";
const LIVE_FLIGHTS = "Live flight search isn't available right now.";
const FOOTER =
  "City, dates, and who is going. One request covers flights, hotels, cars, restaurants, and bars.";

function args(argv) {
  const out = {};
  for (let i = 2; i < argv.length; i += 1) {
    const key = argv[i];
    if (!key.startsWith("--")) throw new Error(`unexpected ${key}`);
    const value = argv[i + 1];
    if (!value || value.startsWith("--")) throw new Error(`missing value for ${key}`);
    out[key.slice(2)] = value;
    i += 1;
  }
  for (const name of ["feature", "ui", "api", "out"]) {
    if (!out[name]) throw new Error(`missing --${name}`);
  }
  return out;
}

function messageText(message) {
  const content = message?.content;
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((block) => (typeof block === "string" ? block : block?.text || ""))
      .join("\n");
  }
  return "";
}

async function loadState(api, threadId) {
  const response = await fetch(`${api}/threads/${threadId}/state`);
  const body = await response.text();
  if (!response.ok) {
    throw new Error(`GET /threads/${threadId}/state -> ${response.status} ${body.slice(0, 400)}`);
  }
  const json = JSON.parse(body);
  const values = json.values || json;
  return { json, values };
}

function requireIncludes(haystack, needle, label) {
  if (!haystack.includes(needle)) {
    throw new Error(`${label} missing ${JSON.stringify(needle)}`);
  }
}

function requireExcludes(haystack, needle, label) {
  if (haystack.includes(needle)) {
    throw new Error(`${label} still contains ${JSON.stringify(needle)}`);
  }
}

function requireEqual(actual, expected, label) {
  if (actual !== expected) {
    throw new Error(`${label}: got ${JSON.stringify(actual)} want ${JSON.stringify(expected)}`);
  }
}

async function waitText(page, text, timeout) {
  await page.getByText(text).first().waitFor({ timeout });
}

async function send(page, text) {
  const box = page.getByPlaceholder("City, dates, and who is going");
  const button = page.getByRole("button", { name: "Send" });
  await box.waitFor();
  // The composer is a controlled textarea. Setting it before hydration finishes
  // leaves Send disabled, so retry until React has accepted the text.
  let sent = false;
  let lastError;
  for (let attempt = 0; attempt < 20 && !sent; attempt += 1) {
    await box.evaluate((el, value) => {
      const setter = Object.getOwnPropertyDescriptor(
        window.HTMLTextAreaElement.prototype,
        "value",
      ).set;
      setter.call(el, value);
      el.dispatchEvent(new Event("input", { bubbles: true }));
    }, text);
    try {
      await button.click({ timeout: 1000 });
      sent = true;
    } catch (err) {
      lastError = err;
      await page.waitForTimeout(250);
    }
  }
  if (!sent) throw lastError;
  await page
    .getByRole("button", { name: "Cancel" })
    .waitFor({ state: "visible", timeout: 20000 })
    .catch(() => {});
  await page.getByRole("button", { name: "Send" }).waitFor({ state: "visible", timeout: 180000 });
}

async function shot(page, file, anchor) {
  if (anchor) {
    const loc = page.getByText(anchor, { exact: false }).last();
    if (await loc.count()) await loc.scrollIntoViewIfNeeded();
  }
  await page.screenshot({ path: file });
}

async function main() {
  const flags = args(process.argv);
  await mkdir(flags.out, { recursive: true });
  const chrome =
    process.env.CHROME_PATH ||
    "/usr/local/bin/google-chrome";
  const browser = await chromium.launch({
    executablePath: chrome,
    headless: true,
    args: ["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
  });
  const context = await browser.newContext({
    viewport: { width: 1280, height: 900 },
    recordHar: { path: path.join(flags.out, "network.har"), content: "embed" },
  });
  const page = await context.newPage();
  const consoleLog = [];
  page.on("console", (msg) => consoleLog.push(`${msg.type()}: ${msg.text()}`));
  page.on("pageerror", (err) => consoleLog.push(`pageerror: ${err.message}`));
  try {
    await page.goto(flags.ui, { waitUntil: "domcontentloaded", timeout: 60000 });
    const testUser = page.getByRole("button", { name: "Continue as test user" });
    if (await testUser.count()) {
      await testUser.click();
    }
    await page.getByRole("heading", { name: "Trip planner" }).waitFor({ timeout: 60000 });
    const failed = page.getByText("Failed to connect to LangGraph server");
    if (await failed.count()) {
      throw new Error("UI toast: Failed to connect to LangGraph server");
    }

    if (flags.feature === "landing-summary") {
      await page.getByText(FOOTER, { exact: true }).waitFor();
      await page.getByRole("button", { name: "Plan 3 days in Lisbon in March" }).waitFor();
      await page.getByPlaceholder("City, dates, and who is going").waitFor();
      const text = await page.locator("body").innerText();
      requireIncludes(text, "Trip planner", "landing");
      requireIncludes(text, FOOTER, "landing footer");
      await shot(page, path.join(flags.out, "page.png"), FOOTER);
      await writeFile(path.join(flags.out, "page.txt"), text);
    } else if (flags.feature === "plan-trip") {
      await send(page, OPENING);
      await waitText(page, "Trip plan for unspecified", 180000);
      await waitText(page, ASSUMED, 30000);
      const text = await page.locator("body").innerText();
      const html = await page.content();
      for (const needle of [
        "Trip plan for unspecified",
        "search_flights",
        "search_hotels",
        "suggest_rental_cars",
        "2027-07-10",
        "2027-07-20",
        "supplier tools were not called",
        "Destination: unspecified",
        "Origin: San Jose",
        ASSUMED,
        FACTS_JULY,
      ]) {
        requireIncludes(`${text}\n${html}`, needle, "plan");
      }
      const threadId = new URL(page.url()).searchParams.get("threadId");
      if (!threadId) throw new Error("URL has no threadId");
      const { json, values } = await loadState(flags.api, threadId);
      requireEqual(values.origin, "San Jose", "origin");
      requireEqual(values.destination, "unspecified", "destination");
      requireEqual(values.start_date, "2027-07-10", "start_date");
      requireEqual(values.end_date, "2027-07-20", "end_date");
      requireEqual(values.guest_count, "1", "guest_count");
      requireEqual(values.genre, "city break", "genre");
      if (values.driver_age) {
        throw new Error(`driver_age should be unset, got ${JSON.stringify(values.driver_age)}`);
      }
      await writeFile(path.join(flags.out, "state.json"), JSON.stringify(json, null, 2));
      await writeFile(path.join(flags.out, "thread.txt"), page.url() + "\n");
      await shot(page, path.join(flags.out, "page.png"), ASSUMED);
      await writeFile(path.join(flags.out, "page.txt"), text);
    } else if (flags.feature === "follow-up") {
      await send(page, OPENING);
      await waitText(page, ASSUMED, 180000);
      await send(page, FOLLOW_UP);
      await waitText(page, AGE_54, 180000);
      const text = await page.locator("body").innerText();
      const html = await page.content();
      requireIncludes(`${text}\n${html}`, AGE_54, "follow-up footer");
      requireIncludes(`${text}\n${html}`, FACTS_FOLLOW, "follow-up facts");
      const threadId = new URL(page.url()).searchParams.get("threadId");
      if (!threadId) throw new Error("URL has no threadId");
      const { json, values } = await loadState(flags.api, threadId);
      requireEqual(values.origin, "San Jose", "origin");
      requireEqual(values.destination, "unspecified", "destination");
      requireEqual(values.start_date, "2026-12-28", "start_date");
      requireEqual(values.end_date, "2027-01-03", "end_date");
      requireEqual(String(values.driver_age), "54", "driver_age");
      const messages = values.messages || [];
      const lastAi = [...messages].reverse().find((message) => message.type === "ai" && messageText(message));
      const lastText = messageText(lastAi);
      requireIncludes(lastText, AGE_54, "last assistant message");
      requireExcludes(lastText, "assumed driver age 30", "last assistant message");
      requireIncludes(lastText, "Flights:", "rebuilt flights section");
      requireIncludes(lastText, GOOGLE_FOLLOW, "rebuilt Google Flights link");
      requireIncludes(lastText, KAYAK_FOLLOW, "rebuilt Kayak link");
      requireIncludes(`${text}\n${html}`, GOOGLE_FOLLOW, "follow-up page");
      requireIncludes(`${text}\n${html}`, KAYAK_FOLLOW, "follow-up page");
      const facts = messages.map(messageText).filter((item) => item.startsWith("Resolved trip facts:"));
      if (!facts.includes(FACTS_FOLLOW + " Search flights, hotels, cars, restaurants, and bars for these dates.")) {
        throw new Error(`facts notes were ${JSON.stringify(facts)}`);
      }
      await writeFile(path.join(flags.out, "state.json"), JSON.stringify(json, null, 2));
      await writeFile(path.join(flags.out, "thread.txt"), page.url() + "\n");
      await shot(page, path.join(flags.out, "page.png"), KAYAK_FOLLOW);
      await writeFile(path.join(flags.out, "page.txt"), text);
    } else if (flags.feature === "kiwi-403") {
      if (!flags["stub-log"]) throw new Error("missing --stub-log");
      await send(page, OPENING);
      await waitText(page, LIVE_FLIGHTS, 180000);
      const text = await page.locator("body").innerText();
      const html = await page.content();
      const blob = `${text}\n${html}`;
      for (const needle of [LIVE_FLIGHTS, GOOGLE, KAYAK, "search_hotels", "suggest_rental_cars", "2027-07-10", "2027-07-20"]) {
        requireIncludes(blob, needle, "kiwi-403");
      }
      requireExcludes(blob.toLowerCase(), "in the past", "kiwi-403");
      const stub = await readFile(flags["stub-log"], "utf8");
      requireIncludes(stub, "403", "stub log");
      const threadId = new URL(page.url()).searchParams.get("threadId");
      if (!threadId) throw new Error("URL has no threadId");
      const { json, values } = await loadState(flags.api, threadId);
      requireEqual(values.start_date, "2027-07-10", "start_date");
      requireEqual(values.end_date, "2027-07-20", "end_date");
      requireEqual(values.destination, "unspecified", "destination");
      await writeFile(path.join(flags.out, "state.json"), JSON.stringify(json, null, 2));
      await writeFile(path.join(flags.out, "stub.log"), stub);
      await writeFile(path.join(flags.out, "thread.txt"), page.url() + "\n");
      await shot(page, path.join(flags.out, "page.png"), LIVE_FLIGHTS);
      await writeFile(path.join(flags.out, "page.txt"), text);
    } else {
      throw new Error(`unknown feature ${flags.feature}`);
    }
    await writeFile(path.join(flags.out, "console.txt"), consoleLog.join("\n") + "\n");
    console.log(`PASS ${flags.feature}`);
  } finally {
    await context.close();
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err.stack || err.message || err);
  process.exit(1);
});
