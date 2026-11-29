from fastapi import FastAPI
from fastapi.testclient import TestClient

from queryrag.config import Settings
from queryrag.main import add_cors

FRONTEND = "http://localhost:3000"


def make_client(origins: list[str]) -> TestClient:
    app = FastAPI()

    @app.get("/ping")
    def ping() -> dict[str, str]:
        return {"status": "ok"}

    add_cors(app, origins)
    return TestClient(app)


def preflight(client: TestClient, origin: str):
    return client.options(
        "/ping",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "X-Session-ID",
        },
    )


def test_allowed_origin_passes_preflight() -> None:
    response = preflight(make_client([FRONTEND]), FRONTEND)

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == FRONTEND
    assert "x-session-id" in response.headers["access-control-allow-headers"].lower()


def test_other_origin_is_not_allowed() -> None:
    response = preflight(make_client([FRONTEND]), "https://evil.example")

    assert "access-control-allow-origin" not in response.headers


def test_no_origins_means_no_cors_headers() -> None:
    response = make_client([]).get("/ping", headers={"Origin": FRONTEND})

    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_request_id_header_is_exposed_to_the_browser() -> None:
    response = make_client([FRONTEND]).get("/ping", headers={"Origin": FRONTEND})

    assert "x-request-id" in response.headers["access-control-expose-headers"].lower()


def test_cors_origins_setting_is_split_on_commas() -> None:
    settings = Settings(cors_origins=" http://localhost:3000 , http://127.0.0.1:3000 ,")

    assert settings.cors_origin_list() == [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
