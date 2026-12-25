"""Node 4: run the validated SQL with the read-only database user."""
from app.agent.state import AgentState
from app.db.connection import run_query


def execute(state: AgentState) -> AgentState:
    try:
        df = run_query(state["sql"])
    except Exception as exc:
        # Keep the first line of the driver's message: it names the bad column/table
        message = str(getattr(exc, "orig", exc)).strip().splitlines()[0]
        history = state.get("history", []) + [{"sql": state["sql"], "error": message}]
        return {"error": message, "error_kind": "database", "history": history}

    history = state.get("history", []) + [{"sql": state["sql"], "error": None}]
    return {"result": df, "error": None, "history": history}
