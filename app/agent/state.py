"""The agent's shared state: every node reads from it and returns updates to it."""
from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    question: str        # user's question (input)
    use_retrieval: bool  # input flag: True = only relevant tables (default), False = full schema
    explain: bool        # input flag: False = skip the natural-language answer (evals)
    context: list[dict[str, str]]  # input: previous turns [{"question", "sql"}] for follow-ups
    tables: list[str]    # tables chosen by retrieval ([] = full schema)
    schema: str          # schema text given to the LLM
    join_hints: str | None  # join conditions for the chosen tables (None = all)
    sql: str             # latest generated SQL
    error: str | None    # latest validation or database error (None = ok)
    error_kind: str      # "validation" | "database"
    attempts: int        # how many times SQL has been generated
    history: list[dict[str, Any]]  # every attempt: {"sql", "error"} - for debugging/evals
    result: Any          # pandas DataFrame from the database
    answer: str          # final natural-language answer
