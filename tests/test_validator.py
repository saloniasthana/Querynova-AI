"""Unit tests for the sqlglot validator - no database or LLM needed.

    python -m pytest -q
"""
import pytest

from app.agent.validator import validate_sql

TABLES = {
    "customers", "orders", "order_items", "products", "sellers",
    "order_payments", "order_reviews", "product_category_translation",
}


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM olist.orders",
    "SELECT * FROM orders LIMIT 5",
    "WITH m AS (SELECT order_id FROM olist.orders) SELECT COUNT(*) FROM m",
    "SELECT 1 UNION SELECT 2",
    "SELECT o.order_id FROM olist.orders o JOIN olist.customers c ON o.customer_id = c.customer_id",
    "SELECT * FROM generate_series(1, 3)",
])
def test_valid_queries_pass(sql):
    assert validate_sql(sql, TABLES) is None


@pytest.mark.parametrize("sql, expected", [
    ("", "Empty"),
    ("DELETE FROM olist.orders", "Only SELECT"),
    ("DROP TABLE olist.orders", "Only SELECT"),
    ("UPDATE olist.orders SET order_status = 'x'", "Only SELECT"),
    ("SELECT 1; DROP TABLE olist.orders", "one SQL statement"),
    ("WITH d AS (DELETE FROM olist.orders RETURNING *) SELECT * FROM d", "Forbidden"),
    ("SELECT * FROM olist.users", "Unknown table 'users'"),
    ("SELECT * FROM public.orders", "Only the 'olist' schema"),
    ("SELECT * FROM pg_catalog.pg_roles", "Only the 'olist' schema"),
    ("SELEC * FROM olist.orders", ""),  # any error is fine
])
def test_invalid_queries_blocked(sql, expected):
    error = validate_sql(sql, TABLES)
    assert error is not None
    assert expected in error
