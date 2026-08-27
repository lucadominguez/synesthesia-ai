import { describe, expect, it } from "vitest";

import { requestAnalysis, requestHealth } from "./analyze";


describe("requestAnalysis", () => {
  it("posts exact text and motion to the local endpoint", async () => {
    const calls: Array<{ input: RequestInfo | URL; init?: RequestInit }> = [];
    const fetcher: typeof fetch = async (input, init) => {
      calls.push({ input, init });
      return new Response(
        JSON.stringify({ source_sha256: "sha256:" + "a".repeat(64), spans: [] }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    };

    const result = await requestAnalysis("Alpha beta", false, fetcher);

    expect(calls).toHaveLength(1);
    expect(calls[0].input).toBe("/v1/analyze");
    expect(calls[0].init?.method).toBe("POST");
    expect(JSON.parse(String(calls[0].init?.body))).toEqual({
      text: "Alpha beta",
      motion: false,
    });
    expect(result.source_sha256).toBe("sha256:" + "a".repeat(64));
  });

  it("surfaces server detail without fabricating a response", async () => {
    const fetcher: typeof fetch = async () =>
      new Response(JSON.stringify({ detail: "real inference unavailable" }), {
        status: 503,
        headers: { "content-type": "application/json" },
      });

    await expect(requestAnalysis("Alpha", false, fetcher)).rejects.toThrow(
      "real inference unavailable",
    );
  });
});

describe("requestHealth", () => {
  it("accepts a responsive healthy server", async () => {
    const calls: Array<RequestInfo | URL> = [];
    const fetcher: typeof fetch = async (input) => {
      calls.push(input);
      return new Response(JSON.stringify({ status: "ok" }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    };

    await expect(requestHealth(fetcher)).resolves.toBeUndefined();
    expect(calls).toEqual(["/healthz"]);
  });

  it("rejects a failed heartbeat response", async () => {
    const fetcher: typeof fetch = async () =>
      new Response(JSON.stringify({ status: "unavailable" }), {
        status: 503,
        headers: { "content-type": "application/json" },
      });

    await expect(requestHealth(fetcher)).rejects.toThrow(
      "server heartbeat failed",
    );
  });

  it("rejects a malformed heartbeat payload", async () => {
    const fetcher: typeof fetch = async () =>
      new Response(JSON.stringify({ status: "unknown" }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });

    await expect(requestHealth(fetcher)).rejects.toThrow(
      "server heartbeat failed",
    );
  });
});
