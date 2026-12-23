import NextAuth from "next-auth";
import Credentials from "next-auth/providers/credentials";
import Google from "next-auth/providers/google";

import {
  isE2ETestAuthEnabled,
  isGoogleSignInAllowed,
  safeCallbackUrl,
} from "@/lib/auth-config";

const trustHost = ["1", "true"].includes(
  (process.env.AUTH_TRUST_HOST ?? "").trim().toLowerCase(),
);

const providers = [
  Google({
    clientId: process.env.AUTH_GOOGLE_ID,
    clientSecret: process.env.AUTH_GOOGLE_SECRET,
    authorization: {
      params: {
        scope: "openid email profile",
      },
    },
  }),
  ...(isE2ETestAuthEnabled()
    ? [
        Credentials({
          id: "e2e",
          name: "E2E Test",
          credentials: {
            email: { label: "Email", type: "email" },
          },
          authorize: async (credentials) => {
            if (!isE2ETestAuthEnabled()) return null;
            const email =
              typeof credentials?.email === "string" && credentials.email.trim()
                ? credentials.email.trim()
                : "e2e@example.com";
            return {
              id: "e2e-user",
              name: "E2E Test User",
              email,
            };
          },
        }),
      ]
    : []),
];

export const { handlers, auth, signIn, signOut } = NextAuth({
  // Boot without AUTH_SECRET so /login can name the missing variable.
  // Sign-in stays disabled until AUTH_SECRET and the Google client are set.
  secret:
    process.env.AUTH_SECRET?.trim() ||
    "trip-planner-unconfigured-placeholder-secret",
  trustHost,
  session: { strategy: "jwt" },
  pages: { signIn: "/login", error: "/login" },
  providers,
  callbacks: {
    async signIn({ account, profile }) {
      if (account?.provider === "e2e") {
        return isE2ETestAuthEnabled();
      }
      if (account?.provider === "google") {
        return isGoogleSignInAllowed(profile, process.env.AUTH_ALLOWED_EMAILS);
      }
      return false;
    },
    async redirect({ url, baseUrl }) {
      return safeCallbackUrl(url, baseUrl);
    },
  },
});
