"""Node 1: choose the schema the LLM sees.

Default: hybrid retrieval (FAISS + keywords + join expansion) -> only relevant tables.
Fallback: the full schema, if retrieval is switched off or fails for any reason.
"""
from app.agent.state import AgentState
from app.db.schema import get_schema_text

START = {"attempts": 0, "history": [], "error": None}


def load_schema(state: AgentState) -> AgentState:
    if state.get("use_retrieval", True):
        try:
            from app.retrieval.retriever import join_hints_for, retrieve_tables

            # A follow-up ("only 2018") says little on its own: search with the
            # previous question as well so its tables stay available
            previous = [turn["question"] for turn in (state.get("context") or [])[-1:]]
            found = retrieve_tables(" ".join(previous + [state["question"]]))
            tables = found.tables
            schema = get_schema_text(tables)
            if found.category_values:   # value linking: tell the LLM the exact values
                schema += ("\n\nCategory values matching the question "
                           "(product_category_name_english): " + ", ".join(found.category_values))
            return {**START, "tables": tables, "schema": schema,
                    "join_hints": join_hints_for(tables) or "(single table - no joins needed)"}
        except Exception as exc:  # retrieval is an optimisation, never a point of failure
            print(f"[schema] retrieval failed ({exc.__class__.__name__}), using full schema")

    return {**START, "tables": [], "schema": get_schema_text(), "join_hints": None}
