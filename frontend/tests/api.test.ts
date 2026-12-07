import { afterEach, describe, expect, it, vi } from "vitest";
import {
  friendlyErrorMessage,
  listDocuments,
  uploadDocument,
  waitForDocumentIndexing,
} from "../lib/api";

const DOCUMENT_ID = "11111111-1111-4111-8111-111111111111";
const SESSION_ID = "22222222-2222-4222-8222-222222222222";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function documentSnapshot(
  status: string,
  progress: number,
  progress_stage: string,
) {
  return {
    id: DOCUMENT_ID,
    filename: "report.pdf",
    content_type: "application/pdf",
    status,
    progress,
    progress_stage,
    page_count: status === "indexed" ? 3 : 0,
    chunk_count: status === "indexed" ? 8 : 0,
    content_hash: null,
    error_message: null,
    created_at: "2026-09-09T00:00:00Z",
    updated_at: "2026-09-09T00:00:00Z",
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("friendlyErrorMessage", () => {
  it("explains a duplicate upload without exposing the raw error shape", () => {
    expect(
      friendlyErrorMessage(409, {
        detail: { code: "duplicate_document", message: "already uploaded" },
      }),
    ).toBe("That PDF is already in this workspace.");
  });

  it("uses the document cap returned by the API", () => {
    expect(
      friendlyErrorMessage(409, {
        detail: { code: "document_limit_reached", limit: 3 },
      }),
    ).toContain("3 PDFs");
  });

  it("shows the provider's friendly rate-limit message", () => {
    expect(
      friendlyErrorMessage(429, {
        detail: "The AI model is busy right now. Please try again soon.",
      }),
    ).toContain("busy right now");
  });

  it("explains server-side file-size validation", () => {
    expect(friendlyErrorMessage(413, {})).toBe(
      "This PDF is larger than the server's upload limit.",
    );
  });

  it("sends the temporary session ID on API requests", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse([]));
    vi.stubGlobal("fetch", fetchMock);

    await listDocuments(SESSION_ID);
    const init = fetchMock.mock.calls[0]?.[1] as RequestInit;
    expect(fetchMock).toHaveBeenCalledWith("/api/documents", expect.any(Object));
    expect(new Headers(init.headers).get("X-Session-ID")).toBe(SESSION_ID);
  });
});

describe("uploadDocument", () => {
  it("starts server-side indexing without treating browser transfer bytes as progress", async () => {
    const response = {
      document_id: DOCUMENT_ID,
      filename: "report.pdf",
      status: "processing",
      progress: 0,
      progress_stage: "parsing",
    };
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(response, 202));
    vi.stubGlobal("fetch", fetchMock);

    const file = new File(["%PDF-1.4"], "report.pdf", { type: "application/pdf" });
    await expect(uploadDocument(SESSION_ID, file)).resolves.toEqual(response);

    const [path, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(path).toBe("/api/documents/upload");
    expect(init.method).toBe("POST");
    expect(new Headers(init.headers).get("X-Session-ID")).toBe(SESSION_ID);
    expect(init.body).toBeInstanceOf(FormData);
    expect((init.body as FormData).get("file")).toBe(file);
  });
});

describe("waitForDocumentIndexing", () => {
  it("reports backend chunking and embedding progress through indexed 100%", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse(documentSnapshot("processing", 0, "parsing")))
      .mockResolvedValueOnce(jsonResponse(documentSnapshot("processing", 37, "embedding")))
      .mockResolvedValueOnce(jsonResponse(documentSnapshot("processing", 92, "storing")))
      .mockResolvedValueOnce(jsonResponse(documentSnapshot("indexed", 100, "complete")));
    vi.stubGlobal("fetch", fetchMock);
    const onProgress = vi.fn();

    const indexed = await waitForDocumentIndexing(
      SESSION_ID,
      DOCUMENT_ID,
      onProgress,
      { intervalMs: 0 },
    );

    expect(indexed.status).toBe("indexed");
    expect(onProgress.mock.calls.map(([update]) => update.progress)).toEqual([
      0,
      37,
      92,
      100,
    ]);
    expect(onProgress.mock.calls.map(([update]) => update.progress_stage)).toEqual([
      "parsing",
      "embedding",
      "storing",
      "complete",
    ]);
    expect(fetchMock).toHaveBeenCalledTimes(4);
  });

  it("never shows 100% while the backend still reports processing", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse(documentSnapshot("processing", 100, "storing")))
      .mockResolvedValueOnce(jsonResponse(documentSnapshot("indexed", 100, "complete")));
    vi.stubGlobal("fetch", fetchMock);
    const onProgress = vi.fn();

    await waitForDocumentIndexing(SESSION_ID, DOCUMENT_ID, onProgress, { intervalMs: 0 });

    expect(onProgress.mock.calls.map(([update]) => update.progress)).toEqual([99, 100]);
  });

  it("surfaces a processing failure without reporting completion", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse(documentSnapshot("failed", 95, "failed")));
    vi.stubGlobal("fetch", fetchMock);
    const onProgress = vi.fn();

    await expect(
      waitForDocumentIndexing(SESSION_ID, DOCUMENT_ID, onProgress, { intervalMs: 0 }),
    ).rejects.toMatchObject({ status: 422 });
    expect(onProgress).toHaveBeenCalledWith({
      status: "failed",
      progress: 95,
      progress_stage: "failed",
    });
  });
});
