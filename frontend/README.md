# QueryRAG frontend

The frontend is a small Next.js + TypeScript app. It exports static files to `frontend/out`; FastAPI serves those files at `/` after the export exists.

## Requirements

- Node.js 20.9 or newer
- npm

## Local development

1. Start PostgreSQL using the repository's existing `local-db/docker-compose.yml`.
2. **Folder:** `~/queryRAG/backend` — in **Terminal 1**, start FastAPI using the repo `.env`:

   ```bash
   cd ~/queryRAG/backend && uv run --env-file "$HOME/queryRAG/.env" uvicorn queryrag.main:app --reload
   ```

3. **Folder:** `~/queryRAG/frontend` — in **Terminal 2**, install packages and start Next.js:

   ```bash
   cd ~/queryRAG/frontend && npm ci && npm run dev
   ```

Open `http://localhost:3000`. The browser requests relative `/api/...` URLs. During development, the Next.js server proxies those requests to FastAPI on port 8000; the browser never calls the backend by a localhost URL. Production is a static export served from the same FastAPI origin.

The session ID is held in page memory only, not browser storage. Refreshing starts a new empty session. Inactive sessions are cleaned up after 60 minutes. V0's shared AI provider receives the question and selected passages, so do not upload confidential files; verify important answers against their cited passages.

## Checks

Run from `frontend/`:

```bash
npm run api:types:check
npm test
npm run typecheck
npm run build
```

`api:types:check` regenerates TypeScript definitions from `../docs/api/openapi.yaml` and checks for drift. `npm run build` creates the static `out/` folder. It is generated output and is not committed. Run the build before backend pytest so the FastAPI static-serving integration test runs.
