"""Show exactly what Gemini sees and says for one eval question.

The /query endpoint hides the model's raw reply when it abstains
(it swaps in the standard insufficient-evidence message). This script
rebuilds the same prompt and prints the raw reply, so we can see WHY
the model refused.

Every run uses a fresh session: it uploads the eval document, searches it,
then deletes it again.

Usage (from ~/queryRAG, with the server running):
    uv run --project backend --env-file "$HOME/queryRAG/.env" \
        python scripts/debug_prompt.py q07
"""

import argparse
import json
import time
from pathlib import Path
from uuid import uuid4

import httpx

from queryrag.config import get_settings
from queryrag.generation import (
    Evidence,
    build_grounded_prompt,
    filter_relevant_evidence,
    is_abstention_reply,
)
from queryrag.providers.gemini import create_gemini_generator

QUESTIONS_FILE = Path("eval/efta_faqs_questions.json")


def load_question(question_id: str) -> tuple[str, Path]:
    """Return the question text and the PDF it is about."""
    data = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))

    for item in data["questions"]:
        if item["id"] == question_id:
            return item["question"], Path(data["document"])

    raise SystemExit(f"Question {question_id} not found in {QUESTIONS_FILE}")


def wait_for_indexing(client: httpx.Client, document_id: str) -> None:
    """Wait until the background ingestion job succeeds or fails."""
    deadline = time.monotonic() + 600
    while True:
        response = client.get(f"/api/documents/{document_id}", timeout=30)
        response.raise_for_status()
        document = response.json()
        status = str(document.get("status", "")).lower()

        if status == "indexed":
            if document.get("progress") != 100:
                raise RuntimeError("The API marked the document indexed below 100%.")
            return
        if status == "failed":
            raise RuntimeError(
                str(document.get("error_message") or "The PDF could not be indexed.")
            )
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for document indexing to finish.")

        time.sleep(0.75)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question_id", help="e.g. q07")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--show-prompt", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    question, pdf_path = load_question(args.question_id)

    with httpx.Client(
        base_url=args.base_url,
        headers={"X-Session-ID": str(uuid4())},  # a fresh, empty session
        timeout=300,
    ) as client:
        uploaded = client.post(
            "/api/documents/upload",
            files={"file": (pdf_path.name, pdf_path.read_bytes(), "application/pdf")},
        ).raise_for_status()
        document_id = str(uploaded.json()["document_id"])

        try:
            wait_for_indexing(client, document_id)
            # Same retrieval the /query endpoint uses, via the /search endpoint.
            response = client.post(
                "/api/search",
                json={"query": question, "limit": args.limit},
            ).raise_for_status()
        finally:
            client.delete(f"/api/documents/{document_id}")

    evidence = [
        Evidence(
            document_id=item["document_id"],
            filename=item["filename"],
            page_number=item["page_number"],
            chunk_index=item["chunk_index"],
            text=item["text"],
            distance=item["distance"],
        )
        for item in response.json()["results"]
    ]
    kept = filter_relevant_evidence(evidence, settings.max_evidence_distance)

    print(f"Question: {question}\n")
    print(f"Evidence kept (distance <= {settings.max_evidence_distance}):")
    for item in kept:
        print(
            f"  page {item.page_number:>2}  chunk {item.chunk_index}  "
            f"distance={item.distance:.3f}"
        )

    prompt = build_grounded_prompt(question, kept)

    if args.show_prompt:
        print("\n===== PROMPT SENT TO GEMINI =====")
        print(prompt)
        print("===== END PROMPT =====")

    reply = create_gemini_generator().generate(prompt)

    print("\n===== RAW GEMINI REPLY =====")
    print(reply)
    print("===== END REPLY =====")
    print(f"\nCounted as abstention: {is_abstention_reply(reply)}")


if __name__ == "__main__":
    main()
