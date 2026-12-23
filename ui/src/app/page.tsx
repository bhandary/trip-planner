import { redirect } from "next/navigation";

import { auth } from "@/auth";
import { ChatApp } from "./chat-app";
import { isE2ETestAuthEnabled, missingAuthEnv } from "@/lib/auth-config";

export const dynamic = "force-dynamic";

export default async function DemoPage() {
  if (!isE2ETestAuthEnabled() && missingAuthEnv().length > 0) {
    redirect("/login");
  }

  const session = await auth();
  if (!session?.user) redirect("/login");

  return (
    <ChatApp
      user={{
        name: session.user.name,
        email: session.user.email,
        image: session.user.image,
      }}
    />
  );
}
