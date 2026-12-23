import { redirect, unstable_rethrow } from "next/navigation";

import { auth } from "@/auth";
import { LoginScreen } from "@/components/auth/login-screen";
import { isE2ETestAuthEnabled, missingAuthEnv } from "@/lib/auth-config";

export const dynamic = "force-dynamic";

export default async function LoginPage({
  searchParams,
}: {
  searchParams: Promise<{ error?: string | string[] }>;
}) {
  const missingEnv = missingAuthEnv();
  const e2eEnabled = isE2ETestAuthEnabled();
  if (missingEnv.length === 0 || e2eEnabled) {
    try {
      const session = await auth();
      if (session?.user) redirect("/");
    } catch (error) {
      unstable_rethrow(error);
    }
  }

  const params = await searchParams;
  const error = Array.isArray(params.error) ? params.error[0] : params.error;

  return (
    <LoginScreen
      missingEnv={missingEnv}
      e2eEnabled={e2eEnabled}
      error={error}
    />
  );
}
