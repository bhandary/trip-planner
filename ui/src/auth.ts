import NextAuth from "next-auth";
import Credentials from "next-auth/providers/credentials";
import Google from "next-auth/providers/google";

import {
  isE2ETestAuthEnabled,
  isGoogleSignInAllowed,
  readTrustHost,
  safeCallbackUrl,
} from "@/lib/auth-config";

const trustHost = readTrustHost();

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
  ...(trustHost === undefined ? {} : { trustHost }),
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
