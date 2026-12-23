"use client";

import { Instrument_Serif } from "next/font/google";
import { useState } from "react";
import { signIn } from "next-auth/react";

const instrument = Instrument_Serif({
  weight: "400",
  subsets: ["latin"],
});

function GoogleMark() {
  return (
    <svg
      aria-hidden="true"
      width="18"
      height="18"
      viewBox="0 0 18 18"
    >
      <path
        fill="#4285F4"
        d="M17.64 9.2c0-.637-.057-1.251-.164-1.84H9v3.481h4.844a4.14 4.14 0 0 1-1.796 2.716v2.259h2.908c1.702-1.567 2.684-3.875 2.684-6.615z"
      />
      <path
        fill="#34A853"
        d="M9 18c2.43 0 4.467-.806 5.956-2.18l-2.908-2.259c-.806.54-1.837.86-3.048.86-2.344 0-4.328-1.584-5.036-3.711H.957v2.332A8.997 8.997 0 0 0 9 18z"
      />
      <path
        fill="#FBBC05"
        d="M3.964 10.71A5.41 5.41 0 0 1 3.682 9c0-.593.102-1.17.282-1.71V4.958H.957A8.996 8.996 0 0 0 0 9c0 1.452.348 2.827.957 4.042l3.007-2.332z"
      />
      <path
        fill="#EA4335"
        d="M9 3.58c1.321 0 2.508.454 3.44 1.345l2.582-2.58C13.463.891 11.426 0 9 0A8.997 8.997 0 0 0 .957 4.958L3.964 7.29C4.672 5.163 6.656 3.58 9 3.58z"
      />
    </svg>
  );
}

function loginErrorMessage(error?: string): string | null {
  if (!error) return null;
  switch (error) {
    case "AccessDenied":
      return "This Google account cannot sign in.";
    case "OAuthCallbackError":
    case "OAuthSignInError":
    case "Callback":
      return "Sign-in did not finish.";
    case "Configuration":
      return "Sign-in is not configured correctly.";
    case "Verification":
      return "The sign-in link is no longer valid.";
    default:
      return "Sign-in did not finish.";
  }
}

export function LoginScreen({
  missingEnv,
  e2eEnabled,
  error,
}: {
  missingEnv: string[];
  e2eEnabled: boolean;
  error?: string;
}) {
  const configured = missingEnv.length === 0;
  const errorMessage = loginErrorMessage(error);
  const [pending, setPending] = useState<"google" | "e2e" | null>(null);

  return (
    <div className="min-h-dvh w-full overflow-x-hidden bg-[#f3f5f2] text-stone-900">
      <main className="mx-auto flex min-h-dvh w-full max-w-[430px] flex-col justify-center px-5 py-10">
        <p className="text-[11px] font-medium tracking-[0.16em] text-stone-400 uppercase">
          Travel planner
        </p>
        <h1
          className={`${instrument.className} mt-3 text-[2.7rem] leading-none tracking-tight`}
        >
          Trip Planner
        </h1>
        <p className="mt-4 text-sm leading-6 text-stone-600">
          Sign in with Google to plan trips, itineraries, and local
          recommendations.
        </p>

        {errorMessage ? (
          <p
            role="alert"
            className="mt-5 text-sm leading-6 text-stone-700"
            data-testid="login-error"
          >
            {errorMessage}
          </p>
        ) : null}

        {configured ? (
          <button
            type="button"
            disabled={pending !== null}
            aria-busy={pending === "google"}
            data-testid="continue-google"
            className="mt-8 flex h-12 w-full items-center justify-center gap-3 rounded-full bg-white text-sm font-medium text-stone-800 shadow-sm ring-1 ring-black/10 transition-colors hover:bg-stone-200 hover:ring-black/20 focus-visible:ring-2 focus-visible:ring-stone-500 focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-60"
            onClick={() => {
              setPending("google");
              void signIn("google", { redirectTo: "/" });
            }}
          >
            <GoogleMark />
            {pending === "google"
              ? "Continuing with Google…"
              : "Continue with Google"}
          </button>
        ) : (
          <div
            className="mt-8 text-sm leading-6 text-stone-600"
            data-testid="auth-unconfigured"
          >
            <p className="font-medium text-stone-800">
              Google sign-in is not configured.
            </p>
            <p className="mt-2">
              Missing environment{" "}
              {missingEnv.length === 1 ? "variable" : "variables"}:
            </p>
            <ul className="mt-2 list-disc pl-5 font-mono text-xs text-stone-800">
              {missingEnv.map((name) => (
                <li key={name}>{name}</li>
              ))}
            </ul>
          </div>
        )}

        {e2eEnabled ? (
          <button
            type="button"
            disabled={pending !== null}
            aria-busy={pending === "e2e"}
            className="mt-3 flex h-12 w-full items-center justify-center rounded-full bg-stone-900 text-sm font-medium text-white transition-colors hover:bg-stone-800 focus-visible:ring-2 focus-visible:ring-stone-400 focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-60"
            onClick={() => {
              setPending("e2e");
              void signIn("e2e", {
                email: "e2e@example.com",
                redirectTo: "/",
              });
            }}
          >
            {pending === "e2e" ? "Continuing…" : "Continue as test user"}
          </button>
        ) : null}

        <p className="mt-4 text-xs leading-5 text-stone-500">
          Google is asked only for OpenID, email, and profile. Trip Planner does
          not read Gmail.
        </p>
      </main>
    </div>
  );
}
