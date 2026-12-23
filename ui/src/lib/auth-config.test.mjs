import assert from "node:assert/strict";
import test from "node:test";

import {
  isE2ETestAuthEnabled,
  isGoogleSignInAllowed,
  isPlaceholderAuthValue,
  missingAuthEnv,
  parseAllowedEmails,
  readTrustHost,
  safeCallbackUrl,
} from "./auth-config.ts";

test("parseAllowedEmails splits, trims, and lowercases", () => {
  assert.deepEqual(parseAllowedEmails(" Ada@Gmail.com, bob@example.com "), [
    "ada@gmail.com",
    "bob@example.com",
  ]);
  assert.deepEqual(parseAllowedEmails(""), []);
  assert.deepEqual(parseAllowedEmails(undefined), []);
});

test("isGoogleSignInAllowed requires a verified email", () => {
  assert.equal(
    isGoogleSignInAllowed({
      email: "traveler@gmail.com",
      email_verified: true,
    }),
    true,
  );
  assert.equal(
    isGoogleSignInAllowed({
      email: "traveler@gmail.com",
      email_verified: false,
    }),
    false,
  );
  assert.equal(isGoogleSignInAllowed({ email: "traveler@gmail.com" }), false);
  assert.equal(
    isGoogleSignInAllowed({ email_verified: true, email: "" }),
    false,
  );
  assert.equal(isGoogleSignInAllowed(undefined), false);
});

test("isGoogleSignInAllowed allows any verified account when AUTH_ALLOWED_EMAILS is unset", () => {
  assert.equal(
    isGoogleSignInAllowed(
      { email: "anyone@gmail.com", email_verified: true },
      "",
    ),
    true,
  );
  assert.equal(
    isGoogleSignInAllowed(
      { email: "anyone@gmail.com", email_verified: true },
      undefined,
    ),
    true,
  );
});

test("isGoogleSignInAllowed fails closed when AUTH_ALLOWED_EMAILS has no valid emails", () => {
  assert.equal(
    isGoogleSignInAllowed(
      { email: "anyone@gmail.com", email_verified: true },
      " , ",
    ),
    false,
  );
  assert.equal(
    isGoogleSignInAllowed(
      { email: "anyone@gmail.com", email_verified: true },
      ",",
    ),
    false,
  );
});

test("isGoogleSignInAllowed matches AUTH_ALLOWED_EMAILS case-insensitively", () => {
  const allowed = "Traveler@Gmail.com, other@example.com";
  assert.equal(
    isGoogleSignInAllowed(
      { email: "traveler@gmail.com", email_verified: true },
      allowed,
    ),
    true,
  );
  assert.equal(
    isGoogleSignInAllowed(
      { email: "stranger@gmail.com", email_verified: true },
      allowed,
    ),
    false,
  );
});

test("missingAuthEnv names unset required variables only", () => {
  assert.deepEqual(
    missingAuthEnv({
      AUTH_SECRET: "placeholder",
      AUTH_GOOGLE_ID: "",
      AUTH_GOOGLE_SECRET: "   ",
      AUTH_URL: "http://localhost:3000",
    }),
    ["AUTH_GOOGLE_ID", "AUTH_GOOGLE_SECRET"],
  );
  assert.deepEqual(
    missingAuthEnv({
      AUTH_SECRET: "placeholder",
      AUTH_GOOGLE_ID: "id",
      AUTH_GOOGLE_SECRET: "secret",
      AUTH_URL: "",
    }),
    ["AUTH_URL"],
  );
  assert.deepEqual(
    missingAuthEnv({
      AUTH_SECRET: "placeholder",
      AUTH_GOOGLE_ID: "id",
      AUTH_GOOGLE_SECRET: "secret",
      AUTH_URL: "http://localhost:3000",
    }),
    [],
  );
});

test("missingAuthEnv rejects .env.example placeholder strings", () => {
  assert.equal(
    isPlaceholderAuthValue("replace-with-a-long-random-string"),
    true,
  );
  assert.equal(isPlaceholderAuthValue("replace-with-google-client-id"), true);
  assert.equal(isPlaceholderAuthValue("<google oauth client id>"), true);
  assert.equal(isPlaceholderAuthValue("real-secret-value"), false);
  assert.deepEqual(
    missingAuthEnv({
      AUTH_SECRET: "replace-with-a-long-random-string",
      AUTH_GOOGLE_ID: "<google oauth client id>",
      AUTH_GOOGLE_SECRET: "replace-with-google-client-secret",
      AUTH_URL: "http://localhost:3000",
    }),
    ["AUTH_SECRET", "AUTH_GOOGLE_ID", "AUTH_GOOGLE_SECRET"],
  );
});

test("readTrustHost stays unset unless configured or AUTH_URL is set", () => {
  assert.equal(readTrustHost({}), undefined);
  assert.equal(readTrustHost({ AUTH_TRUST_HOST: "true" }), true);
  assert.equal(readTrustHost({ AUTH_TRUST_HOST: "false" }), false);
  assert.equal(readTrustHost({ AUTH_URL: "http://localhost:3000" }), true);
  assert.equal(
    readTrustHost({ AUTH_URL: "replace-with-ui-origin" }),
    undefined,
  );
});

test("safeCallbackUrl keeps same-origin paths and rejects open redirects", () => {
  const origin = "http://127.0.0.1:3000";
  assert.equal(safeCallbackUrl("/", origin), `${origin}/`);
  assert.equal(safeCallbackUrl("/login", origin), `${origin}/login`);
  assert.equal(safeCallbackUrl(`${origin}/login`, origin), `${origin}/login`);
  assert.equal(safeCallbackUrl("https://evil.example/phish", origin), origin);
  assert.equal(safeCallbackUrl("//evil.example", origin), origin);
  assert.equal(safeCallbackUrl("/\\evil.example", origin), origin);
  assert.equal(safeCallbackUrl("", origin), origin);
});

test("isE2ETestAuthEnabled is off in production and when unset", () => {
  assert.equal(
    isE2ETestAuthEnabled({ NODE_ENV: "development", E2E_TEST_AUTH: "1" }),
    true,
  );
  assert.equal(
    isE2ETestAuthEnabled({ NODE_ENV: "production", E2E_TEST_AUTH: "1" }),
    false,
  );
  assert.equal(isE2ETestAuthEnabled({ NODE_ENV: "development" }), false);
  assert.equal(
    isE2ETestAuthEnabled({ NODE_ENV: "test", E2E_TEST_AUTH: "1" }),
    true,
  );
});
