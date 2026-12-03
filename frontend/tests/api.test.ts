import { describe, expect, it, vi } from "vitest";
import { friendlyErrorMessage, listDocuments } from "../lib/api";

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
    const fetchMock = vi.fn().mockResolvedValue(
      new Response("[]", {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    try {
      await listDocuments("11111111-1111-4111-8111-111111111111");
      const init = fetchMock.mock.calls[0]?.[1] as RequestInit;
      expect(fetchMock).toHaveBeenCalledWith("/api/documents", expect.any(Object));
      expect(new Headers(init.headers).get("X-Session-ID")).toBe(
        "11111111-1111-4111-8111-111111111111",
      );
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
