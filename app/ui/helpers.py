"""Small pure helpers for the Streamlit app - kept apart so they can be unit tested
(importing streamlit_app.py renders the whole page)."""
import numbers

import pandas as pd

MAX_CONTEXT_TURNS = 2
MAX_QUESTION_CHARS = 500


def md(text: str) -> str:
    """Streamlit renders $...$ as LaTeX; our answers contain R$ amounts."""
    return text.replace("$", "\\$")


def fmt(value) -> str:
    """1234567 -> '1,234,567', 12.3456 -> '12.35' (numpy types included)."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, numbers.Integral):
        return f"{value:,}"
    if isinstance(value, numbers.Real):
        return f"{value:,.2f}"
    return str(value)


def is_unanswerable(df: pd.DataFrame | None) -> bool:
    """True for the agent's marker result: SELECT 'UNANSWERABLE' AS error."""
    return (df is not None and list(df.columns) == ["error"] and len(df) == 1
            and df.iloc[0, 0] == "UNANSWERABLE")


def context_from_history(messages: list[dict]) -> list[dict]:
    """Last successful question/SQL pairs, so follow-ups like 'only 2018' work."""
    turns, question = [], None
    for m in messages:
        if m["role"] == "user":
            question = m["content"]
        elif question and m.get("sql") and not m.get("error"):
            turns.append({"question": question, "sql": m["sql"]})
    return turns[-MAX_CONTEXT_TURNS:]


def check_question(question: str, asked: int, limit: int) -> str | None:
    """Guard for a public deployment: None if the question may run, else the reason.

    limit = 0 means unlimited (local use).
    """
    if len(question) > MAX_QUESTION_CHARS:
        return f"Please keep questions under {MAX_QUESTION_CHARS} characters."
    if limit and asked >= limit:
        return (f"This demo allows {limit} question{'s' if limit != 1 else ''} per session (to protect the shared "
                "LLM quota). Refresh the page to start a new session.")
    return None
