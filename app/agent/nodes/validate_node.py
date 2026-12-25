"""Node 3: static validation with sqlglot before touching the database."""
from app import config
from app.agent.state import AgentState
from app.agent.validator import validate_sql
from app.db.schema import get_table_names


def validate(state: AgentState) -> AgentState:
    error = validate_sql(state["sql"], get_table_names(), schema=config.DB_SCHEMA)
    history = state.get("history", []) + ([{"sql": state["sql"], "error": error}] if error else [])
    return {"error": error, "error_kind": "validation", "history": history}
