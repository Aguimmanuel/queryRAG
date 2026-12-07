import type { components } from "./api.generated";

export type DocumentRead = components["schemas"]["DocumentRead"];
export type UploadResponse = components["schemas"]["UploadResponse"];
export type AnswerResponse = components["schemas"]["AnswerResponse"];

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly retryAfterSeconds?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

type JsonRecord = Record<string, unknown>;

function isRecord(value: unknown): value is JsonRecord {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Turn the API's documented error shapes into short, human-readable messages. */
export function friendlyErrorMessage(status: number, body: unknown): string {
  const detail = isRecord(body) ? body.detail : undefined;
  const detailRecord = isRecord(detail) ? detail : undefined;
  const code = detailRecord?.code;

  if (status === 409 && code === "duplicate_document") {
    return "That PDF is already in this workspace.";
  }

  if (status === 409 && code === "document_limit_reached") {
    const limit = detailRecord?.limit;
    return typeof limit === "number"
      ? `This workspace is full (${limit} PDFs). Delete one before adding another.`
      : "This workspace is full. Delete a PDF before adding another.";
  }

  if (status === 400) return "The selected PDF is empty.";
  if (status === 413) return "This PDF is larger than the server's upload limit.";
  if (status === 415) return "Only PDF files are supported.";
  if (status === 422 && typeof detail === "string") return detail;
  if (status === 422) {
    return "The request could not be processed. Check the PDF or question and try again.";
  }
  if (status === 429 && typeof detail === "string") return detail;
  if (status === 429) return "The AI provider is busy. Please wait a moment and try again.";
  if (status === 502) return "The answer provider did not respond. Please try again.";
  if (status === 503) return "Answer generation is not configured right now.";
  if (status === 404) return "That document is no longer in this workspace.";

  if (typeof detail === "string" && detail.trim()) return detail;
  return "Something went wrong. Please try again.";
}

async function requestJson<T>(
  path: string,
  sessionId: string,
  init: RequestInit = {},
): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("X-Session-ID", sessionId);

  // Let the browser set multipart boundaries for FormData; JSON requests are strings.
  if (typeof init.body === "string") {
    headers.set("Content-Type", "application/json");
  }

  let response: Response;
  try {
    response = await fetch(path, { ...init, headers });
  } catch {
    throw new ApiError(
      0,
      "Can't reach QueryRAG. Check that the API is running, then try again.",
    );
  }

  if (!response.ok) {
    let body: unknown;
    try {
      body = await response.json();
    } catch {
      body = undefined;
    }

    const retryAfter = Number(response.headers.get("Retry-After"));
    throw new ApiError(
      response.status,
      friendlyErrorMessage(response.status, body),
      Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter : undefined,
    );
  }

  if (response.status === 204) return undefined as T;

  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError(response.status, "The server returned an unexpected response.");
  }
}

export function listDocuments(sessionId: string): Promise<DocumentRead[]> {
  return requestJson<DocumentRead[]>("/api/documents", sessionId);
}

export function getDocument(
  sessionId: string,
  documentId: string,
): Promise<DocumentRead> {
  return requestJson<DocumentRead>(
    `/api/documents/${encodeURIComponent(documentId)}`,
    sessionId,
  );
}

export type IndexingProgress = Pick<
  DocumentRead,
  "status" | "progress" | "progress_stage"
>;

export function uploadDocument(
  sessionId: string,
  file: File,
): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);
  return requestJson<UploadResponse>("/api/documents/upload", sessionId, {
    method: "POST",
    body: form,
  });
}

export async function waitForDocumentIndexing(
  sessionId: string,
  documentId: string,
  onProgress?: (update: IndexingProgress) => void,
  options: { intervalMs?: number; timeoutMs?: number } = {},
): Promise<DocumentRead> {
  const intervalMs = options.intervalMs ?? 750;
  const timeoutMs = options.timeoutMs ?? 10 * 60 * 1000;
  const startedAt = Date.now();

  while (true) {
    const document = await getDocument(sessionId, documentId);
    const status = document.status.toLowerCase();
    if (status === "indexed" && document.progress !== 100) {
      throw new ApiError(500, "The server marked indexing complete without 100% progress.");
    }
    const progress = status === "indexed"
      ? 100
      : Math.min(99, Math.max(0, document.progress));

    onProgress?.({
      status: document.status,
      progress,
      progress_stage: document.progress_stage,
    });

    if (status === "indexed") return document;

    if (status === "failed") {
      throw new ApiError(422, "The PDF could not be processed. Please try another file.");
    }

    if (Date.now() - startedAt >= timeoutMs) {
      throw new ApiError(408, "Indexing is taking longer than expected. Please try again later.");
    }

    await new Promise<void>((resolve) => setTimeout(resolve, intervalMs));
  }
}

export function deleteDocument(sessionId: string, documentId: string): Promise<void> {
  return requestJson<void>(
    `/api/documents/${encodeURIComponent(documentId)}`,
    sessionId,
    { method: "DELETE" },
  );
}

export function askQuestion(
  sessionId: string,
  query: string,
): Promise<AnswerResponse> {
  const body: components["schemas"]["AnswerRequest"] = {
    query,
    limit: 5,
  };

  return requestJson<AnswerResponse>("/api/query", sessionId, {
    method: "POST",
    body: JSON.stringify(body),
  });
}
