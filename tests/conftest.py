"""Shared test fixtures.

Unit tests never touch the network: the LLM and the database are replaced by fakes,
so they are fast, free and give the same result every run (also in CI).
Tests that need the real Neon database / Groq API are marked `integration` and
are skipped when the credentials are missing:

    python -m pytest -m "not integration"     # what CI runs
    python -m pytest                          # everything (needs .env)
"""
import pandas as pd
import pytest

TABLES = {
    "customers", "orders", "order_items", "products", "sellers",
    "order_payments", "order_reviews", "product_category_translation",
}


class FakeLLM:
    """Returns scripted replies in order and records every prompt it was sent."""

    def __init__(self, replies: list[str], answer: str = "There were 42 orders."):
        self.replies = list(replies)
        self.answer = answer
        self.sql_calls: list[list[dict]] = []
        self.answer_calls: list[list[dict]] = []

    def sql(self, messages: list[dict], temperature: float = 0) -> str:
        self.sql_calls.append(messages)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    def explain(self, messages: list[dict], temperature: float = 0) -> str:
        self.answer_calls.append(messages)
        return self.answer


class FakeDB:
    """Runs a 'query' by looking it up: SQL containing a key -> that DataFrame or error."""

    def __init__(self, rules: dict[str, pd.DataFrame | Exception]):
        self.rules = rules
        self.executed: list[str] = []

    def run_query(self, sql: str, max_rows: int = 1000) -> pd.DataFrame:
        self.executed.append(sql)
        if "UNANSWERABLE" in sql:
            return pd.DataFrame({"error": ["UNANSWERABLE"]})
        for key, outcome in self.rules.items():
            if key in sql:
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome
        return pd.DataFrame({"total_orders": [42]})


@pytest.fixture
def fake_agent(monkeypatch):
    """Patch the agent's outside world; returns a function that installs fakes."""
    def install(replies: list[str], db_rules: dict | None = None,
                answer: str = "There were 42 orders."):
        llm, db = FakeLLM(replies, answer), FakeDB(db_rules or {})
        monkeypatch.setattr("app.agent.sql_generator.chat", llm.sql)
        monkeypatch.setattr("app.agent.nodes.answer_node.chat", llm.explain)
        monkeypatch.setattr("app.agent.nodes.execute_node.run_query", db.run_query)
        monkeypatch.setattr("app.agent.nodes.validate_node.get_table_names", lambda: TABLES)
        monkeypatch.setattr("app.agent.nodes.schema_node.get_schema_text",
                            lambda tables=None: "olist.orders(order_id text, order_status text)")
        return llm, db
    return install
