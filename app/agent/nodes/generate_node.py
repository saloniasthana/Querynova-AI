"""Node 2: ask the LLM for SQL - or for a fix, if the previous attempt failed."""
from app.agent.sql_generator import generate_sql
from app.agent.state import AgentState


def generate(state: AgentState) -> AgentState:
    retrying = bool(state.get("error"))
    sql = generate_sql(
        question=state["question"],
        schema=state["schema"],
        join_hints=state.get("join_hints"),
        previous_sql=state.get("sql") if retrying else None,
        error=state.get("error") if retrying else None,
        error_kind=state.get("error_kind", "database"),
        context=state.get("context"),
    )
    return {"sql": sql, "attempts": state.get("attempts", 0) + 1, "error": None}
