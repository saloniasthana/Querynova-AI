"""Tests for hybrid schema retrieval (local embedding model, no LLM calls).

    python -m pytest -q
"""
import pytest

from app.retrieval.retriever import (
    _join_graph,
    _load_index,
    _shortest_path,
    join_hints_for,
    matching_categories,
    retrieve_tables,
)


def needs_category_values():
    """Value linking ("furniture" -> products) needs category names read from the DB."""
    if not _load_index()[1].get("category_values"):
        pytest.skip("index was built without database access (CI) - no category values")


def test_join_path_connects_customers_to_products():
    path = _shortest_path(_join_graph(), {"customers"}, "products")
    assert path == ["customers", "orders", "order_items", "products"]


@pytest.mark.parametrize("question, must_have", [
    ("How many orders are there?", {"orders"}),
    ("Most popular payment method", {"order_payments"}),
    ("Which categories get the worst reviews?",
     {"order_reviews", "orders", "order_items", "products", "product_category_translation"}),
    ("Which seller earned the most revenue in 2018?", {"sellers", "order_items", "orders"}),
    ("How much did customers in RJ spend on furniture?",
     {"customers", "orders", "order_items", "products"}),
])
def test_retrieval_finds_needed_tables(question, must_have):
    if "furniture" in question:
        needs_category_values()
    assert must_have <= set(retrieve_tables(question).tables)


def test_simple_question_sends_few_tables():
    assert len(retrieve_tables("How many orders were canceled?").tables) <= 2


def test_category_value_linking():
    needs_category_values()
    values = matching_categories("How much was spent on furniture?")
    assert "furniture_decor" in values and "office_furniture" in values
    assert matching_categories("How many orders per year?") == []


def test_join_hints_only_for_selected_tables():
    hints = join_hints_for(["orders", "customers"])
    assert "olist.orders.customer_id = olist.customers.customer_id" in hints
    assert "order_items" not in hints
