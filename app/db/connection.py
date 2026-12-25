"""Database access: one shared engine, and a helper that returns a DataFrame."""
from functools import lru_cache

import pandas as pd
from sqlalchemy import Engine, create_engine, text

from app import config


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create the engine once and reuse it (it holds a connection pool)."""
    url = config.require("DATABASE_URL", config.DATABASE_URL)
    return create_engine(url, pool_pre_ping=True)


def run_query(sql: str, max_rows: int = config.MAX_RESULT_ROWS) -> pd.DataFrame:
    """Execute a SELECT and return at most `max_rows` rows as a DataFrame."""
    with get_engine().connect() as conn:
        result = conn.execute(text(sql))
        rows = result.fetchmany(max_rows)
        return pd.DataFrame(rows, columns=list(result.keys()))
