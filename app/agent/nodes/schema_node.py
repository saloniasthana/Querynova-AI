"""Node 1: load the database schema the LLM is allowed to use."""
from app.agent.state import AgentState
from app.db.schema import get_schema_text


def load_schema(state: AgentState) -> AgentState:
    # Week 2 Part B: replace with FAISS retrieval of only the relevant tables
    return {"schema": get_schema_text(), "attempts": 0, "history": [], "error": None}
