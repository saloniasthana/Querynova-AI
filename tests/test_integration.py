"""Checks against the real Neon database (read-only role). Skipped without DATABASE_URL.

    python -m pytest -m integration
"""
import pytest

from app import config

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not config.DATABASE_URL, reason="DATABASE_URL not set"),
]


def test_all_eight_tables_exist():
    from app.db.schema import get_table_names
    from tests.conftest import TABLES

    assert get_table_names() == TABLES


def test_agent_role_is_read_only():
    from sqlalchemy import text

    from app.db.connection import get_engine

    with get_engine().connect() as conn, pytest.raises(Exception, match="read-only"):
        conn.execute(text("DELETE FROM olist.sellers WHERE false"))


def test_gold_sql_runs_and_returns_rows():
    from app.db.connection import run_query
    from evals.run_eval import load_questions

    for q in load_questions():
        assert len(run_query(q["gold_sql"])) > 0, q["id"]
