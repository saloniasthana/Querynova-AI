"""The agent's shared state: every node reads from it and returns updates to it."""
from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    question: str        # user's question (input)
    schema: str          # schema text given to the LLM
    sql: str             # latest generated SQL
    error: str | None    # latest validation or database error (None = ok)
    error_kind: str      # "validation" | "database"
    attempts: int        # how many times SQL has been generated
    history: list[dict[str, Any]]  # every attempt: {"sql", "error"} - for debugging/evals
    result: Any          # pandas DataFrame from the database
    answer: str          # final natural-language answer
