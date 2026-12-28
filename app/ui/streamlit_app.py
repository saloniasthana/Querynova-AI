"""QueryNova AI - Streamlit web app (chat + dashboard).

    streamlit run app/ui/streamlit_app.py
"""
import logging
import sys
from pathlib import Path

# `streamlit run` puts only this file's folder on sys.path; add the project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from app import config  # noqa: E402
from app.agent.graph import stream_ask  # noqa: E402
from app.ui.dashboard import render_dashboard  # noqa: E402
from app.ui.helpers import (  # noqa: E402
    check_question,
    context_from_history,
    fmt,
    friendly_error,
    is_unanswerable,
    md,
)
from app.utils.charts import choose_chart, prepare  # noqa: E402

log = logging.getLogger("querynova")

EXAMPLES = [
    "Top 5 product categories by revenue",
    "Monthly number of orders in 2017",
    "What percentage of orders were delivered late?",
    "Average review score by payment type",
    "Which seller states have the slowest delivery?",
    "How much did customers in RJ spend on furniture?",
]

AVATARS = {"user": "👤", "assistant": "📊"}

STEP_LABELS = {
    "load_schema": "Finding the relevant tables",
    "generate": "Writing SQL",
    "validate": "Checking the SQL",
    "execute": "Running the query",
    "answer": "Explaining the result",
    "give_up": "Stopping",
}

st.set_page_config(page_title="QueryNova AI", page_icon="📊", layout="wide")


# ---------------------------------------------------------------- warm-up
@st.cache_resource(show_spinner="Loading the schema index and embedding model...")
def warm_up() -> bool:
    """Load the DB schema, FAISS index and embedding model once per server."""
    from app.db.schema import get_schema
    from app.retrieval.retriever import retrieve_tables

    get_schema()
    retrieve_tables("orders")
    return True


# ---------------------------------------------------------------- rendering
def explain_error(exc: Exception) -> str:
    """Friendly text for the page; the full traceback goes to the terminal."""
    log.error("QueryNova error", exc_info=exc)
    return friendly_error(exc)


def ask_later(question: str) -> None:
    """Button callback: runs before the page redraws, which then answers the question."""
    st.session_state.pending = question


def example_buttons(examples: list[str], key: str) -> None:
    """Clickable example questions, two per row (three would cut off long ones)."""
    for start in range(0, len(examples), 2):
        for i, col in enumerate(st.columns(2), start=start):
            if i < len(examples):
                col.button(examples[i], key=f"{key}_{i}", width="stretch",
                           on_click=ask_later, args=(examples[i],))


def render_welcome() -> None:
    st.header("What would you like to know?")
    st.markdown("Ask about orders, revenue, customers, sellers, deliveries or reviews. "
                "You get a plain-English answer, a chart and the SQL behind it.")
    example_buttons(EXAMPLES, key="welcome")
    st.caption("Follow-ups work too, e.g. *now only for 2018*.")


def render_result(msg: dict, key: str) -> None:
    df = msg.get("df")
    if is_unanswerable(df) and not msg.get("error"):
        st.markdown("I can't answer that from the Olist data. It covers orders, products, "
                    "payments, deliveries and reviews from 2016 to 2018. Try one of these:")
        example_buttons(EXAMPLES[:4], key=f"suggest_{key}")
        return

    st.markdown(md(msg["content"]))
    if df is not None and not msg.get("error"):
        spec = choose_chart(df)
        shown = prepare(df)
        if spec.kind == "metric":
            cols = st.columns(min(len(shown.columns), 4))
            for col, name in zip(cols, shown.columns, strict=False):
                col.metric(name.replace("_", " ").capitalize(), fmt(shown[name].iloc[0]))
        elif spec.figure is not None:
            st.plotly_chart(spec.figure, width="stretch", key=f"chart_{key}")

        with st.expander(f"Result table ({len(df)} rows)", expanded=spec.kind == "table"):
            st.dataframe(shown, hide_index=True, width="stretch")
            st.download_button("Download CSV", shown.to_csv(index=False).encode("utf-8"),
                               file_name="querynova_result.csv", mime="text/csv",
                               key=f"csv_{key}")

    if msg.get("sql"):
        tables = ", ".join(msg.get("tables") or []) or "full schema"
        attempts = msg.get("attempts", 1)
        with st.expander(f"SQL · tables: {tables} · {attempts} attempt"
                         f"{'s' if attempts != 1 else ''}"):
            st.code(msg["sql"], language="sql")
            for i, step in enumerate(msg.get("history", []), start=1):
                if step.get("error"):
                    st.caption(f"Attempt {i} failed and was corrected: {step['error']}")


def run_question(question: str, use_retrieval: bool, context: list[dict]) -> dict:
    state: dict = {}
    with st.status("Thinking...", expanded=False) as status:
        for node, state in stream_ask(question, use_retrieval=use_retrieval, context=context):
            label = STEP_LABELS.get(node, node)
            if node == "load_schema" and state.get("tables"):
                label += f": {', '.join(state['tables'])}"
            if node in ("validate", "execute") and state.get("error"):
                label += " - error, retrying"
            status.update(label=label + "...")
            st.write(f"✓ {label}")
        failed = bool(state.get("error"))
        status.update(label="Could not answer" if failed else "Done",
                      state="error" if failed else "complete")
    return {
        "role": "assistant",
        "content": state.get("answer") or "No answer.",
        "sql": state.get("sql"),
        "df": state.get("result"),
        "tables": state.get("tables"),
        "attempts": state.get("attempts", 0),
        "history": state.get("history", []),
        "error": state.get("error"),
    }


# ---------------------------------------------------------------- page
def main() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("asked", 0)   # questions sent to the LLM

    with st.sidebar:
        st.title("📊 QueryNova AI")
        st.caption("Ask questions about the Olist e-commerce data in plain English.")
        use_retrieval = st.toggle("Schema retrieval", value=True,
                                  help="On: send the LLM only the relevant tables (FAISS). "
                                       "Off: send all 8 tables.")
        st.markdown("**Try asking**")
        for example in EXAMPLES:
            st.button(example, width="stretch", on_click=ask_later, args=(example,))
        st.divider()
        if st.button("Clear chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()
        limit = config.MAX_QUESTIONS_PER_SESSION
        if limit:
            st.caption(f"Questions left this session: {max(limit - st.session_state.asked, 0)}")
        st.caption("Read-only database access · Groq LLM · LangGraph agent")

    # Read the question first: the welcome screen is hidden as soon as one is asked.
    # (The input box stays pinned to the bottom of the page wherever it is called.)
    typed = st.chat_input("Ask a question about orders, revenue, reviews, sellers...")
    pending = st.session_state.pop("pending", None)
    question = typed or pending

    try:
        warm_up()
    except Exception as exc:   # e.g. the database is unreachable or .env is incomplete
        st.error(explain_error(exc))
        return
    chat_tab, dash_tab = st.tabs(["💬 Chat", "📈 Dashboard"])

    with dash_tab:
        try:
            render_dashboard()
        except Exception as exc:   # a dashboard problem must not block the chat
            st.error(explain_error(exc))

    with chat_tab:
        if not st.session_state.messages and not question:
            render_welcome()
        for i, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
                if msg["role"] == "user":
                    st.markdown(md(msg["content"]))
                else:
                    render_result(msg, key=str(i))

    if question:
        problem = check_question(question, st.session_state.asked,
                                 config.MAX_QUESTIONS_PER_SESSION)
        if problem:
            chat_tab.warning(problem)
            return
        st.session_state.asked += 1
        context = context_from_history(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": question})
        with chat_tab:
            with st.chat_message("user", avatar=AVATARS["user"]):
                st.markdown(md(question))
            with st.chat_message("assistant", avatar=AVATARS["assistant"]):
                try:
                    reply = run_question(question, use_retrieval, context)
                except Exception as exc:   # e.g. network or rate-limit errors
                    reply = {"role": "assistant", "error": str(exc),
                             "content": explain_error(exc)}
                render_result(reply, key=str(len(st.session_state.messages)))
        st.session_state.messages.append(reply)


main()
