"""Shared FastAPI dependencies, written in the Annotated style.

``database: DatabaseSession`` in an endpoint means: "FastAPI, call get_db()
and give me the Session it yields". The type checker sees a plain Session.
"""

from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from queryrag.database import get_db

DatabaseSession = Annotated[Session, Depends(get_db)]
