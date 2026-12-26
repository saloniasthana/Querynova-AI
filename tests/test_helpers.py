"""Small pure functions: SQL cleaning, UI helpers, eval matching, trusted SQL."""
from decimal import Decimal

import pandas as pd
import pytest

from app.agent.sql_generator import clean_sql
from app.agent.validator import validate_sql
from app.ui import dashboard
from app.ui.helpers import check_question, context_from_history, fmt, md
from evals.run_eval import load_questions, results_match
from tests.conftest import TABLES


@pytest.mark.parametrize("raw, expected", [
    ("SELECT 1", "SELECT 1"),
    ("SELECT 1;", "SELECT 1"),
    ("```sql\nSELECT 1;\n```", "SELECT 1"),
    ("Here you go:\n```\nSELECT 1\n```\nHope it helps", "SELECT 1"),
    ("  SELECT 1 ;  ", "SELECT 1"),
])
def test_clean_sql(raw, expected):
    assert clean_sql(raw) == expected


def test_md_escapes_dollar_signs():
    assert md("Revenue was R$ 1,000 and R$ 2,000") == "Revenue was R\\$ 1,000 and R\\$ 2,000"


@pytest.mark.parametrize("value, expected", [
    (1234567, "1,234,567"), (12.3456, "12.35"), ("SP", "SP"), (True, "True"),
])
def test_fmt(value, expected):
    assert fmt(value) == expected


def test_context_from_history_keeps_last_successful_turns():
    messages = [
        {"role": "user", "content": "q1"}, {"role": "assistant", "sql": "S1"},
        {"role": "user", "content": "q2"}, {"role": "assistant", "sql": "S2", "error": "boom"},
        {"role": "user", "content": "q3"}, {"role": "assistant", "sql": "S3"},
        {"role": "user", "content": "q4"}, {"role": "assistant", "sql": "S4"},
    ]
    assert context_from_history(messages) == [{"question": "q3", "sql": "S3"},
                                              {"question": "q4", "sql": "S4"}]


def test_check_question_limits():
    assert check_question("How many orders?", asked=5, limit=0) is None      # unlimited
    assert check_question("How many orders?", asked=2, limit=3) is None
    assert "3 questions" in check_question("How many orders?", asked=3, limit=3)
    assert "500 characters" in check_question("x" * 501, asked=0, limit=0)


def test_results_match_allows_extra_columns_and_any_order():
    gold = pd.DataFrame({"state": ["SP", "RJ"], "revenue": [Decimal("10.04"), Decimal("5.0")]})
    pred = pd.DataFrame({"revenue": [5.0, 10.04], "state": ["RJ", "SP"], "extra": [1, 2]})
    assert results_match(gold, pred)


def test_results_match_treats_whole_decimals_as_integers():
    gold = pd.DataFrame({"year": [2016, 2017], "orders": [329, 45101]})
    pred = pd.DataFrame({"year": [Decimal("2016"), Decimal("2017")], "orders": [329, 45101]})
    assert results_match(gold, pred)


def test_results_match_rejects_wrong_values_or_rows():
    gold = pd.DataFrame({"n": [42]})
    assert not results_match(gold, pd.DataFrame({"n": [41]}))
    assert not results_match(gold, pd.DataFrame({"n": [42, 42]}))
    assert not results_match(gold, None)


@pytest.mark.parametrize("name", ["KPI_SQL", "MONTHLY_SQL", "CATEGORIES_SQL",
                                  "STATES_SQL", "PAYMENTS_SQL"])
def test_dashboard_sql_passes_the_agent_validator(name):
    assert validate_sql(getattr(dashboard, name), TABLES) is None


def test_eval_questions_are_well_formed():
    questions = load_questions()
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "duplicate question ids"
    for q in questions:
        assert {"id", "question", "tables", "gold_sql", "difficulty"} <= q.keys(), q["id"]
        assert q["difficulty"] in {"easy", "medium", "hard", "follow_up", "unanswerable"}
        assert set(q["tables"]) <= TABLES, q["id"]
        assert validate_sql(q["gold_sql"], TABLES) is None, q["id"]
