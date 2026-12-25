"""Read the live table/column structure so the LLM knows what exists."""
from functools import lru_cache

from sqlalchemy import text

from app import config
from app.db.connection import get_engine

SCHEMA_QUERY = """
SELECT table_name, column_name, data_type
FROM information_schema.columns
WHERE table_schema = :schema
ORDER BY table_name, ordinal_position
"""


@lru_cache(maxsize=1)
def get_schema() -> dict[str, list[tuple[str, str]]]:
    """Return {table_name: [(column, type), ...]} for the olist schema."""
    tables: dict[str, list[tuple[str, str]]] = {}
    with get_engine().connect() as conn:
        for table, column, dtype in conn.execute(
            text(SCHEMA_QUERY), {"schema": config.DB_SCHEMA}
        ):
            tables.setdefault(table, []).append(
                (column, dtype.replace(" without time zone", ""))
            )
    return tables


def get_table_names() -> set[str]:
    return set(get_schema())


def get_schema_text(tables: list[str] | None = None) -> str:
    """Compact text for the prompt (all tables, or only `tables`), e.g.

    olist.orders(order_id text, order_status text, order_purchase_timestamp timestamp, ...)
    """
    return "\n".join(
        f"{config.DB_SCHEMA}.{table}({', '.join(f'{c} {t}' for c, t in cols)})"
        for table, cols in get_schema().items()
        if tables is None or table in tables
    )
