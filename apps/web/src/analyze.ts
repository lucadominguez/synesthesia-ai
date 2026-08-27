import type { AnalysisResponse } from "./renderer";

export async function requestAnalysis(
  text: string,
  motion: boolean,
  fetcher: typeof fetch = globalThis.fetch,
): Promise<AnalysisResponse> {
  const response = await fetcher("/v1/analyze", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ text, motion }),
  });
  const payload: unknown = await response.json();
  if (!response.ok) {
    const detail =
      isRecord(payload) && typeof payload.detail === "string"
        ? payload.detail
        : `analysis failed with HTTP ${response.status}`;
    throw new Error(detail);
  }
  if (!isRecord(payload) || typeof payload.source_sha256 !== "string") {
    throw new Error("analysis response is malformed");
  }
  return payload as unknown as AnalysisResponse;
}

export async function requestHealth(
  fetcher: typeof fetch = globalThis.fetch,
): Promise<void> {
  const response = await fetcher("/healthz");
  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    throw new Error("server heartbeat failed");
  }
  if (!response.ok || !isRecord(payload) || payload.status !== "ok") {
    throw new Error("server heartbeat failed");
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
