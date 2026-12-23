import { NextRequest, NextResponse } from "next/server";
import { initApiPassthrough } from "langgraph-nextjs-api-passthrough";

import { auth } from "@/auth";

// This file acts as a proxy for requests to the LangGraph server.
// LANGGRAPH_API_URL stays server-only; the browser talks to same-origin /api.

export const runtime = "nodejs";

function langgraphApiUrl(): string | null {
  const configured = process.env.LANGGRAPH_API_URL?.trim();
  if (configured) return configured;
  if (process.env.NODE_ENV === "production") return null;
  return "http://localhost:2024";
}

const apiUrl = langgraphApiUrl();
const passthrough = apiUrl
  ? initApiPassthrough({
      apiUrl,
      apiKey: process.env.LANGSMITH_API_KEY ?? "",
      runtime: "nodejs",
      disableWarningLog: true,
    })
  : null;

function unauthorized() {
  return NextResponse.json(
    { error: "Unauthorized" },
    { status: 401, headers: { "Cache-Control": "no-store" } },
  );
}

function backendUnconfigured() {
  return NextResponse.json(
    { error: "LangGraph API is not configured" },
    { status: 503, headers: { "Cache-Control": "no-store" } },
  );
}

async function isAuthenticated() {
  const session = await auth();
  return Boolean(session?.user);
}

async function gated(
  handler: ((req: NextRequest) => Promise<NextResponse> | NextResponse) | null,
  req: NextRequest,
) {
  if (!(await isAuthenticated())) return unauthorized();
  if (!handler) return backendUnconfigured();
  return handler(req);
}

export async function GET(req: NextRequest) {
  return gated(passthrough?.GET ?? null, req);
}

export async function POST(req: NextRequest) {
  return gated(passthrough?.POST ?? null, req);
}

export async function PUT(req: NextRequest) {
  return gated(passthrough?.PUT ?? null, req);
}

export async function PATCH(req: NextRequest) {
  return gated(passthrough?.PATCH ?? null, req);
}

export async function DELETE(req: NextRequest) {
  return gated(passthrough?.DELETE ?? null, req);
}

export async function OPTIONS(req: NextRequest) {
  if (!(await isAuthenticated())) return unauthorized();
  if (!passthrough) return backendUnconfigured();
  return passthrough.OPTIONS();
}
