"""Node 5: explain the result in plain English (or explain the failure)."""
from app.agent.llm import chat
from app.agent.prompts import ANSWER_PROMPT
from app.agent.state import AgentState

MAX_ROWS_IN_PROMPT = 30


def answer(state: AgentState) -> AgentState:
    if not state.get("explain", True):          # evals only need the SQL result
        return {"answer": ""}
    df = state["result"]
    if list(df.columns) == ["error"] and len(df) == 1 and df.iloc[0, 0] == "UNANSWERABLE":
        return {"answer": "This question can't be answered from the Olist data."}

    shown = df.head(MAX_ROWS_IN_PROMPT)
    question = state["question"]
    if state.get("context"):
        question += f' (follow-up to: "{state["context"][-1]["question"]}")'
    prompt = ANSWER_PROMPT.format(
        question=question,
        sql=state["sql"],
        row_count=len(df),
        truncated=f", first {MAX_ROWS_IN_PROMPT} shown" if len(df) > MAX_ROWS_IN_PROMPT else "",
        result=shown.to_csv(index=False) if not df.empty else "(no rows)",
    )
    return {"answer": chat([{"role": "user", "content": prompt}])}


def give_up(state: AgentState) -> AgentState:
    return {
        "answer": (f"Sorry, I couldn't produce a working query after "
                   f"{state.get('attempts', 0)} attempts. Last error: {state.get('error')}")
    }
