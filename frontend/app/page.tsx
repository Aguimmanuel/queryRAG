"use client";

import {
  type ChangeEvent,
  type DragEvent,
  type FormEvent,
  type KeyboardEvent,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import {
  ApiError,
  askQuestion,
  deleteDocument,
  listDocuments,
  type AnswerResponse,
  type DocumentRead,
  uploadDocument,
  waitForDocumentIndexing,
} from "../lib/api";
import ReactMarkdown, { type Components } from "react-markdown";
import { rehypeCitationMarkers } from "../lib/citations";

const MAX_DOCUMENTS = 3;

type Theme = "light" | "dark";
type UploadPhase =
  | "queued"
  | "parsing"
  | "chunking"
  | "loading_model"
  | "embedding"
  | "storing"
  | "complete"
  | "failed";

const UPLOAD_PHASE_LABELS: Record<UploadPhase, string> = {
  queued: "Starting indexing…",
  parsing: "Reading PDF…",
  chunking: "Splitting into chunks…",
  loading_model: "Preparing embedding requests…",
  embedding: "Indexing document chunks…",
  storing: "Saving indexed content…",
  complete: "Indexing complete",
  failed: "Indexing failed",
};

type Feedback = {
  tone: "success" | "error";
  text: string;
};

type ChatMessage =
  | { id: string; role: "user"; content: string }
  | { id: string; role: "assistant"; result: AnswerResponse }
  | { id: string; role: "assistant"; error: string };

function toUploadPhase(stage: string): UploadPhase {
  return Object.prototype.hasOwnProperty.call(UPLOAD_PHASE_LABELS, stage)
    ? (stage as UploadPhase)
    : "parsing";
}

function describeError(error: unknown): string {
  if (!(error instanceof ApiError)) {
    return "Something went wrong. Please try again.";
  }

  if (error.retryAfterSeconds) {
    return `${error.message} Try again in about ${error.retryAfterSeconds} seconds.`;
  }

  return error.message;
}

function DocumentIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="icon">
      <path d="M7 3.75h7l4.25 4.3v12.2H7z" />
      <path d="M14 3.9v4.3h4.1M9.7 12h5.8M9.7 15.2h5.8" />
    </svg>
  );
}

function UploadIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="icon">
      <path d="M12 15.5V4.5M7.7 8.8 12 4.5l4.3 4.3M5 15.5v4h14v-4" />
    </svg>
  );
}

function ChevronIcon({ collapsed }: { collapsed: boolean }) {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="icon">
      <path d={collapsed ? "m9 5 7 7-7 7" : "m15 5-7 7 7 7"} />
    </svg>
  );
}

function SendIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="icon">
      <path d="M12 19V5M6 11l6-6 6 6" />
    </svg>
  );
}

function TrashIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="icon">
      <path d="M4.5 7h15M9 7V4.5h6V7m2.2 0-.7 12H7.5L6.8 7M10 10.5v5.5m4-5.5v5.5" />
    </svg>
  );
}

function setThemeColor(theme: Theme) {
  const themeColor = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
  if (themeColor) themeColor.content = theme === "dark" ? "#000000" : "#FFFFFF";
}

function ThemeIcon({ theme }: { theme: Theme }) {
  return theme === "light" ? (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="icon">
      <path d="M20.2 15.2A8.2 8.2 0 0 1 8.8 3.8 8.3 8.3 0 1 0 20.2 15.2Z" />
    </svg>
  ) : (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="icon">
      <circle cx="12" cy="12" r="3.7" />
      <path d="M12 2.8v2M12 19.2v2M4.8 4.8l1.4 1.4m11.6 11.6 1.4 1.4M2.8 12h2m14.4 0h2M4.8 19.2l1.4-1.4M17.8 6.2l1.4-1.4" />
    </svg>
  );
}

function UploadProgress({
  phase,
  percent,
}: {
  phase: UploadPhase;
  percent: number;
}) {
  const label = UPLOAD_PHASE_LABELS[phase];

  return (
    <div className="upload-progress">
      <div className="upload-progress-heading">
        <span>{label}</span>
        <span className="upload-progress-value">{percent}%</span>
      </div>
      <div
        aria-label="Document indexing progress"
        aria-valuemax={100}
        aria-valuemin={0}
        aria-valuenow={percent}
        aria-valuetext={`${percent}% · ${label}`}
        className={`upload-progress-track${phase === "complete" ? " upload-progress-track--complete" : ""}`}
        role="progressbar"
      >
        <span className="upload-progress-fill" style={{ width: `${percent}%` }} />
      </div>
    </div>
  );
}

function citationPreviewId(messageId: string, number: number, index: number) {
  return `source-${messageId}-${number}-${index}`;
}

function AnswerText({
  messageId,
  result,
}: {
  messageId: string;
  result: AnswerResponse;
}) {
  const [openCitation, setOpenCitation] = useState<string | null>(null);
  const [previewPositions, setPreviewPositions] = useState<
    Record<string, { left: number; width: number }>
  >({});
  const citationsByNumber = new Map(
    result.citations.map((citation) => [citation.number, citation]),
  );

  function positionCitationPreview(previewId: string, wrapper: HTMLElement) {
    const bounds = wrapper.getBoundingClientRect();
    const width = Math.min(320, window.innerWidth - 32);
    const left = Math.max(16, Math.min(bounds.left, window.innerWidth - width - 16));
    const position = { left: left - bounds.left, width };

    setPreviewPositions((current) => {
      const previous = current[previewId];
      if (previous?.left === position.left && previous.width === position.width) {
        return current;
      }
      return { ...current, [previewId]: position };
    });
  }

  function renderCitation(number: number, index: number) {
    const citation = citationsByNumber.get(number);
    if (!citation) return `[${number}]`;

    const previewId = citationPreviewId(messageId, number, index);
    return (
      <span
        className={`citation-tooltip${openCitation === previewId ? " citation-tooltip--open" : ""}`}
        key={`citation-${number}-${index}`}
        onMouseEnter={(event) =>
          positionCitationPreview(previewId, event.currentTarget)
        }
      >
        <button
          aria-describedby={previewId}
          aria-label={`Source ${number}: ${citation.filename}, page ${citation.page_number}`}
          className="inline-citation"
          onBlur={() => setOpenCitation(null)}
          onClick={(event) => {
            positionCitationPreview(previewId, event.currentTarget.parentElement!);
            const shouldClose = openCitation === previewId;
            setOpenCitation(shouldClose ? null : previewId);
            if (shouldClose) event.currentTarget.blur();
          }}
          onFocus={(event) =>
            positionCitationPreview(previewId, event.currentTarget.parentElement!)
          }
          type="button"
        >
          [{number}]
        </button>
        <span
          className="citation-preview"
          id={previewId}
          role="tooltip"
          style={previewPositions[previewId]}
        >
          <span className="citation-preview-header">
            <span className="citation-preview-file">{citation.filename}</span>
            <span className="citation-preview-page">Page {citation.page_number}</span>
          </span>
          <span className="citation-preview-text">{citation.text}</span>
        </span>
      </span>
    );
  }

  const components: Components = {
    span: ({ node, children, ...props }) => {
      const marker = node?.data as
        | { citationNumber?: unknown; citationIndex?: unknown }
        | undefined;

      if (
        typeof marker?.citationNumber === "number" &&
        typeof marker.citationIndex === "number"
      ) {
        return renderCitation(marker.citationNumber, marker.citationIndex);
      }

      return <span {...props}>{children}</span>;
    },
  };

  return (
    <div className="answer-copy">
      <ReactMarkdown
        components={components}
        rehypePlugins={[rehypeCitationMarkers]}
      >
        {result.answer}
      </ReactMarkdown>
    </div>
  );
}

function AssistantMessage({ message }: { message: ChatMessage }) {
  if (message.role !== "assistant") return null;
  if ("error" in message) return <p className="assistant-error">{message.error}</p>;

  const result = message.result;

  return (
    <div className="assistant-message">
      {result.insufficient_evidence && (
        <p className="insufficient-label">Not enough evidence</p>
      )}
      <AnswerText messageId={message.id} result={result} />
    </div>
  );
}

export default function Home() {
  const [sessionId, setSessionId] = useState("");
  const [theme, setTheme] = useState<Theme>("dark");
  const sessionInitialized = useRef(false);
  const messagesEnd = useRef<HTMLDivElement>(null);
  const [documents, setDocuments] = useState<DocumentRead[]>([]);
  const [loadingDocuments, setLoadingDocuments] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [libraryFeedback, setLibraryFeedback] = useState<Feedback | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadPhase, setUploadPhase] = useState<UploadPhase>("queued");
  const [dragActive, setDragActive] = useState(false);
  const [libraryCollapsed, setLibraryCollapsed] = useState(false);
  const [mobileView, setMobileView] = useState<"library" | "chat">("library");
  const [deleteTarget, setDeleteTarget] = useState<DocumentRead | null>(null);
  const [deletingDocument, setDeletingDocument] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);

  useEffect(() => {
    let storedTheme: string | null = null;
    try {
      storedTheme = window.localStorage.getItem("queryrag-theme");
    } catch {
      storedTheme = null;
    }

    const nextTheme: Theme =
      storedTheme === "light" || storedTheme === "dark" ? storedTheme : "dark";
    document.documentElement.dataset.theme = nextTheme;
    setThemeColor(nextTheme);
    setTheme(nextTheme);
  }, []);

  function toggleTheme() {
    const nextTheme = theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = nextTheme;
    setThemeColor(nextTheme);
    setTheme(nextTheme);
    try {
      window.localStorage.setItem("queryrag-theme", nextTheme);
    } catch {
      // Theme still changes for this session when storage is unavailable.
    }
  }

  // The ID stays in memory; refreshing starts a new session.
  useEffect(() => {
    if (sessionInitialized.current) return;
    sessionInitialized.current = true;
    setSessionId(window.crypto.randomUUID());
  }, []);

  const refreshDocuments = useCallback(
    async (id: string, showLoading: boolean) => {
      if (showLoading) setLoadingDocuments(true);
      setLoadError(null);

      try {
        setDocuments(await listDocuments(id));
      } catch (error) {
        setLoadError(describeError(error));
      } finally {
        if (showLoading) setLoadingDocuments(false);
      }
    },
    [],
  );

  useEffect(() => {
    if (sessionId) void refreshDocuments(sessionId, true);
  }, [sessionId, refreshDocuments]);

  useEffect(() => {
    messagesEnd.current?.scrollIntoView({ block: "end" });
  }, [messages, asking]);

  const readyDocuments = documents.filter(
    (document) => document.status.toLowerCase() === "indexed",
  );
  const canUpload = Boolean(sessionId) && documents.length < MAX_DOCUMENTS && !uploading;

  async function uploadFile(file: File) {
    if (uploading) return;
    setLibraryFeedback(null);

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setLibraryFeedback({ tone: "error", text: "Choose a PDF file." });
      return;
    }

    if (file.size === 0) {
      setLibraryFeedback({ tone: "error", text: "That PDF is empty." });
      return;
    }

    if (documents.length >= MAX_DOCUMENTS) {
      setLibraryFeedback({
        tone: "error",
        text: `Library limit reached (${MAX_DOCUMENTS}).`,
      });
      return;
    }

    if (!sessionId) {
      setLibraryFeedback({ tone: "error", text: "The workspace is still starting." });
      return;
    }

    setUploading(true);
    setUploadProgress(0);
    setUploadPhase("queued");
    try {
      const queued = await uploadDocument(sessionId, file);
      setUploadProgress(Math.min(99, Math.max(0, queued.progress)));
      setUploadPhase(toUploadPhase(queued.progress_stage));
      await refreshDocuments(sessionId, false);

      const indexed = await waitForDocumentIndexing(
        sessionId,
        queued.document_id,
        (update) => {
          setUploadProgress(
            update.status.toLowerCase() === "indexed"
              ? 100
              : Math.min(99, Math.max(0, update.progress)),
          );
          setUploadPhase(toUploadPhase(update.progress_stage));
        },
      );

      setUploadProgress(100);
      setUploadPhase("complete");
      setLibraryFeedback({
        tone: "success",
        text: `Added · ${indexed.page_count} pages`,
      });
      await refreshDocuments(sessionId, false);
      // Keep the confirmed 100% state visible briefly before clearing the bar.
      await new Promise<void>((resolve) => window.setTimeout(resolve, 450));
    } catch (error) {
      await refreshDocuments(sessionId, false);
      setLibraryFeedback({ tone: "error", text: describeError(error) });
    } finally {
      setUploading(false);
    }
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const input = event.currentTarget;
    const file = input.files?.[0];
    input.value = "";
    if (file) void uploadFile(file);
  }

  function handleDragOver(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    if (canUpload) setDragActive(true);
  }

  function handleDragLeave(event: DragEvent<HTMLDivElement>) {
    const nextTarget = event.relatedTarget;
    if (!nextTarget || !event.currentTarget.contains(nextTarget as Node)) {
      setDragActive(false);
    }
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragActive(false);
    const file = event.dataTransfer.files[0];
    if (file) void uploadFile(file);
  }

  async function handleDelete() {
    const document = deleteTarget;
    if (!document || !sessionId) return;

    setDeletingDocument(document.id);
    setLibraryFeedback(null);

    try {
      await deleteDocument(sessionId, document.id);
      setDocuments((current) => current.filter((item) => item.id !== document.id));
      setLibraryFeedback({ tone: "success", text: "Deleted." });
    } catch (error) {
      setLibraryFeedback({ tone: "error", text: describeError(error) });
    } finally {
      setDeletingDocument(null);
      setDeleteTarget(null);
    }
  }

  async function handleSend(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const content = question.trim();
    if (!content || !sessionId || readyDocuments.length === 0 || asking) return;

    const userMessage: ChatMessage = {
      id: window.crypto.randomUUID(),
      role: "user",
      content,
    };
    setMessages((current) => [...current, userMessage]);
    setQuestion("");
    setAsking(true);

    try {
      const result = await askQuestion(sessionId, content);
      setMessages((current) => [
        ...current,
        { id: window.crypto.randomUUID(), role: "assistant", result },
      ]);
    } catch (error) {
      setMessages((current) => [
        ...current,
        { id: window.crypto.randomUUID(), role: "assistant", error: describeError(error) },
      ]);
    } finally {
      setAsking(false);
    }
  }

  function handleComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      event.currentTarget.form?.requestSubmit();
    }
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <a aria-label="QueryRAG" className="brand" href="/">
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 28 28">
              <path d="M6 5.5h11l5 5v12H6z" />
              <path d="M17 5.8v5h4.8M9.5 15h8.8M9.5 18.5h6" />
            </svg>
          </span>
          <span className="brand-name">QueryRAG</span>
        </a>
        <button
          aria-label={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
          className="theme-toggle"
          onClick={toggleTheme}
          title={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
          type="button"
        >
          <ThemeIcon theme={theme} />
          <span>{theme === "light" ? "Dark mode" : "Light mode"}</span>
        </button>
      </header>

      <nav aria-label="Workspace view" className="mobile-nav">
        <button
          aria-controls="library-panel"
          aria-pressed={mobileView === "library"}
          className="mobile-nav-button"
          onClick={() => {
            setMobileView("library");
            setLibraryCollapsed(false);
          }}
          type="button"
        >
          Library <span className="mobile-nav-count">{documents.length}/{MAX_DOCUMENTS}</span>
        </button>
        <button
          aria-controls="chat-panel"
          aria-pressed={mobileView === "chat"}
          className="mobile-nav-button"
          onClick={() => setMobileView("chat")}
          type="button"
        >
          Chat
        </button>
      </nav>

      <div
        className={`workspace${libraryCollapsed ? " workspace--collapsed" : ""} workspace--mobile-${mobileView}`}
      >
        <aside aria-label="Document library" className="library-panel" id="library-panel">
          <div className="library-heading">
            {!libraryCollapsed && <h2>Library</h2>}
            <button
              aria-expanded={!libraryCollapsed}
              aria-label={libraryCollapsed ? "Expand library" : "Collapse library"}
              className="icon-button collapse-button"
              onClick={() => setLibraryCollapsed((current) => !current)}
              title={libraryCollapsed ? "Expand library" : "Collapse library"}
              type="button"
            >
              <ChevronIcon collapsed={libraryCollapsed} />
            </button>
          </div>

          {!libraryCollapsed && (
            <div className="library-content">
              <div
                aria-busy={uploading}
                className={`drop-zone${dragActive ? " drop-zone--active" : ""}`}
                onDragLeave={handleDragLeave}
                onDragOver={handleDragOver}
                onDrop={handleDrop}
              >
                <UploadIcon />
                <strong>Drag file here to add them to your library</strong>
                <label htmlFor="document-upload">Or choose your file</label>
                <small className="upload-size-note">Max size &lt;10 MB</small>
                <input
                  accept="application/pdf,.pdf"
                  className="visually-hidden"
                  disabled={!canUpload}
                  id="document-upload"
                  onChange={handleFileChange}
                  type="file"
                />
                {uploading && (
                  <UploadProgress phase={uploadPhase} percent={uploadProgress} />
                )}
              </div>

              <div className="document-heading">
                <span>Documents</span>
                <span className="count-pill">{documents.length}/{MAX_DOCUMENTS}</span>
              </div>

              {libraryFeedback && (
                <p
                  className={`feedback feedback--${libraryFeedback.tone}`}
                  role={libraryFeedback.tone === "error" ? "alert" : "status"}
                >
                  {libraryFeedback.text}
                </p>
              )}

              {loadingDocuments ? (
                <div aria-live="polite" className="library-state"><span className="spinner" /></div>
              ) : loadError ? (
                <div className="load-error" role="alert">
                  <span>{loadError}</span>
                  <button
                    className="text-button"
                    onClick={() => void refreshDocuments(sessionId, true)}
                    type="button"
                  >
                    Retry
                  </button>
                </div>
              ) : (
                <ul className="document-list">
                  {documents.map((document) => {
                    const status = document.status.toLowerCase();
                    const statusLabel =
                      status === "indexed"
                        ? "Ready"
                        : status === "processing"
                          ? "Indexing"
                          : status === "uploaded"
                            ? "Queued"
                            : status;
                    const isDeleting = deletingDocument === document.id;

                    return (
                      <li className="document-item" key={document.id}>
                        <span className="document-icon" aria-hidden="true"><DocumentIcon /></span>
                        <div className="document-info">
                          <p className="document-name" title={document.filename}>{document.filename}</p>
                          <span className={`document-status document-status--${status}`}>
                            <span className="status-dot" />
                            {statusLabel}
                          </span>
                        </div>
                        <button
                          aria-label={`Delete ${document.filename}`}
                          className="icon-button delete-button"
                          disabled={isDeleting}
                          onClick={() => setDeleteTarget(document)}
                          title="Delete document"
                          type="button"
                        >
                          {isDeleting ? <span className="spinner" /> : <TrashIcon />}
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}

              <p className="library-note">
                Temporary session · refresh starts fresh · 60-minute cleanup. Selected passages go to the configured AI provider; avoid sensitive PDFs.
              </p>
            </div>
          )}
        </aside>

        <section aria-label="Chat" className="chat-panel" id="chat-panel">
          <div aria-label="Conversation" className="message-list" role="log">
            {messages.length === 0 && !asking && readyDocuments.length > 0 && (
              <div className="empty-state">
                <p>Ask a question about your documents.</p>
              </div>
            )}
            {messages.map((message) => (
              <div
                className={`message-row message-row--${message.role}`}
                key={message.id}
              >
                {message.role === "user" ? (
                  <div className="user-message">{message.content}</div>
                ) : (
                  <AssistantMessage message={message} />
                )}
              </div>
            ))}
            {asking && (
              <div aria-label="Searching documents" className="message-row message-row--assistant" role="status">
                <span className="spinner" />
              </div>
            )}
            <div ref={messagesEnd} />
          </div>

          <form className="composer" onSubmit={handleSend}>
            <label className="visually-hidden" htmlFor="chat-input">Message your documents</label>
            <textarea
              disabled={readyDocuments.length === 0 || asking || !sessionId}
              id="chat-input"
              maxLength={2000}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={handleComposerKeyDown}
              placeholder={readyDocuments.length ? "Message your documents…" : "Add a PDF to start"}
              rows={1}
              value={question}
            />
            <button
              aria-label="Send message"
              className="send-button"
              disabled={!question.trim() || readyDocuments.length === 0 || asking || !sessionId}
              type="submit"
            >
              <SendIcon />
            </button>
          </form>
        </section>
      </div>

      {deleteTarget && (
        <div
          className="delete-confirm-backdrop"
          onMouseDown={(event) => {
            if (
              event.target === event.currentTarget &&
              deletingDocument !== deleteTarget.id
            ) {
              setDeleteTarget(null);
            }
          }}
        >
          <section
            aria-labelledby="delete-confirm-title"
            aria-modal="true"
            className="delete-confirm-dialog"
            onKeyDown={(event) => {
              if (event.key === "Escape" && deletingDocument !== deleteTarget.id) {
                setDeleteTarget(null);
              }
            }}
            role="dialog"
            tabIndex={-1}
          >
            <h2 id="delete-confirm-title">Delete?</h2>
            <div className="delete-confirm-actions">
              <button
                className="delete-confirm-yes"
                disabled={deletingDocument === deleteTarget.id}
                onClick={() => void handleDelete()}
                type="button"
              >
                Yes
              </button>
              <button
                autoFocus
                className="delete-confirm-no"
                disabled={deletingDocument === deleteTarget.id}
                onClick={() => setDeleteTarget(null)}
                type="button"
              >
                No
              </button>
            </div>
          </section>
        </div>
      )}
    </main>
  );
}
