"""Shared pytest fixtures (pytest loads this file automatically)."""

import os
from collections.abc import Iterator
from uuid import UUID, uuid4

import pytest
from sqlalchemy import delete

from queryrag.config import get_settings
from queryrag.database import get_session_factory
from queryrag.models import UserSession
from queryrag.repositories.sessions import touch_session


@pytest.fixture
def db_session_id() -> Iterator[UUID]:
    """A real session row for integration tests; removed again afterwards.

    Deleting the session row also deletes its documents and their chunks
    (ON DELETE CASCADE), so a test can't leave rows behind.
    """
    if not os.getenv("DATABASE_URL"):
        pytest.skip("DATABASE_URL is required for the integration test")

    get_settings.cache_clear()
    session_id = uuid4()

    with get_session_factory()() as database:
        touch_session(database, session_id)
        database.commit()

    yield session_id

    with get_session_factory()() as database:
        database.execute(delete(UserSession).where(UserSession.id == session_id))
        database.commit()
