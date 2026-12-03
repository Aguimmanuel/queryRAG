import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from queryrag.main import app

FRONTEND_OUT = Path(__file__).resolve().parents[2] / "frontend" / "out"
pytestmark = pytest.mark.skipif(
    not FRONTEND_OUT.is_dir(),
    reason=(
        "Build the static frontend with `npm run build` before this integration test"
    ),
)


def test_fastapi_serves_the_static_frontend_and_its_stylesheet() -> None:
    client = TestClient(app)

    page = client.get("/")

    assert page.status_code == 200
    assert "Ask your documents" in page.text

    stylesheet = re.search(r'href="([^"]+\.css)"', page.text)
    assert stylesheet is not None

    css_response = client.get(stylesheet.group(1))

    assert css_response.status_code == 200
    assert ".workspace" in css_response.text
