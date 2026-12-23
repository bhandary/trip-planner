"use client";

import { useFormStatus } from "react-dom";
import { LogOut } from "lucide-react";

import { signOutToLogin } from "@/app/actions/auth";

export type SignedInUser = {
  name?: string | null;
  email?: string | null;
  image?: string | null;
};

function SignOutSubmit({ email }: { email: string }) {
  const { pending } = useFormStatus();

  return (
    <button
      type="submit"
      disabled={pending}
      aria-busy={pending}
      className="inline-flex min-h-[44px] max-w-full items-center gap-2 rounded-full border border-stone-200 bg-white px-3 text-sm font-medium text-stone-800 shadow-sm disabled:cursor-not-allowed disabled:opacity-60 sm:px-4"
    >
      <span className="hidden max-w-[10rem] truncate sm:inline">{email}</span>
      <LogOut className="size-4 shrink-0" />
      <span className="whitespace-nowrap">
        {pending ? "Signing out" : "Sign out"}
      </span>
    </button>
  );
}

export function SignOutButton({ user }: { user: SignedInUser }) {
  const email = user.email?.trim() || user.name?.trim() || "Signed in";

  return (
    <form
      action={signOutToLogin}
      className="min-w-0"
    >
      <SignOutSubmit email={email} />
    </form>
  );
}
