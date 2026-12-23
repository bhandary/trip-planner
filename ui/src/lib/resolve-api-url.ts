export const DEFAULT_API_URL = "/api";

function isAbsoluteHttpUrl(apiUrl: string): boolean {
  return /^https?:\/\//i.test(apiUrl);
}

function selectApiUrl(queryApiUrl: string, envApiUrl?: string): string {
  const candidate = (envApiUrl || queryApiUrl || DEFAULT_API_URL).trim();
  const selected = candidate || DEFAULT_API_URL;
  if (process.env.NODE_ENV === "production" && isAbsoluteHttpUrl(selected)) {
    return DEFAULT_API_URL;
  }
  return selected;
}

function absolutizeApiUrl(apiUrl: string): string {
  if (isAbsoluteHttpUrl(apiUrl)) return apiUrl;
  const path = apiUrl.startsWith("/") ? apiUrl : `/${apiUrl}`;
  if (typeof window !== "undefined" && window.location?.origin) {
    return `${window.location.origin}${path}`;
  }
  // LangGraph Client requires an absolute URL (`new URL(...)`).
  return `http://localhost:3000${path}`;
}

export function resolveApiUrl(queryApiUrl: string, envApiUrl?: string): string {
  return absolutizeApiUrl(selectApiUrl(queryApiUrl, envApiUrl));
}
