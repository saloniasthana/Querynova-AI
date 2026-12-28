"""The Streamlit page itself, run headless with a fake agent (no network, DB or LLM)."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import config

APP = str(Path(__file__).resolve().parents[1] / "app" / "ui" / "streamlit_app.py")


@pytest.fixture
def page(monkeypatch):
    asked = []

    def fake_stream_ask(question, use_retrieval=True, context=None):
        asked.append(question)
        if "weather" in question:
            df, answer = pd.DataFrame({"error": ["UNANSWERABLE"]}), "Not in the data."
        else:
            df, answer = pd.DataFrame({"total_orders": [42]}), "There were 42 orders."
        yield "answer", {"answer": answer, "sql": "SELECT 1", "result": df, "attempts": 1}

    monkeypatch.setattr("app.agent.graph.stream_ask", fake_stream_ask)
    monkeypatch.setattr("app.db.schema.get_schema", lambda: {})
    monkeypatch.setattr("app.retrieval.retriever.retrieve_tables", lambda q: None)
    monkeypatch.setattr("app.ui.dashboard.render_dashboard", lambda: None)
    monkeypatch.setattr(config, "MAX_QUESTIONS_PER_SESSION", 0)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.asked = asked
    return at


def test_welcome_example_asks_once_and_hides_welcome(page):
    assert page.header[0].value == "What would you like to know?"
    page.button(key="welcome_0").click().run()
    assert not page.exception
    assert page.asked == ["Top 5 product categories by revenue"]
    assert not page.header
    assert page.metric[0].value == "42"
    assert [m.avatar for m in page.chat_message] == ["👤", "📊"]
    page.run()
    assert len(page.asked) == 1


def test_unanswerable_shows_suggestions_instead_of_a_result(page):
    page.chat_input[0].set_value("What is the weather?").run()
    assert not page.exception
    assert not page.metric and not page.dataframe and not page.code
    page.button(key="suggest_1_0").click().run()
    assert not page.exception
    assert page.asked == ["What is the weather?", "Top 5 product categories by revenue"]
    assert page.metric[0].value == "42"
