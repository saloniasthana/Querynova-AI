"""The LangGraph workflow end to end, with a fake LLM and a fake database.

These tests check the *control flow* - routing, retries, give-up, follow-up memory -
which is deterministic code even though the real LLM is not.
"""
import pandas as pd

from app.agent.graph import MAX_ATTEMPTS, ask, stream_ask

GOOD_SQL = "SELECT COUNT(*) AS total_orders FROM olist.orders"


def test_happy_path_runs_every_step_once(fake_agent):
    llm, db = fake_agent([GOOD_SQL])
    state = ask("How many orders?", use_retrieval=False)

    assert state["sql"] == GOOD_SQL
    assert state["attempts"] == 1
    assert state["error"] is None
    assert state["result"].iloc[0, 0] == 42
    assert state["answer"] == "There were 42 orders."
    assert db.executed == [GOOD_SQL]


def test_markdown_fences_are_stripped(fake_agent):
    fake_agent([f"```sql\n{GOOD_SQL};\n```"])
    assert ask("How many orders?", use_retrieval=False)["sql"] == GOOD_SQL


def test_database_error_triggers_self_correction(fake_agent):
    bad = "SELECT COUNT(*) FROM olist.orders WHERE status = 'x'"
    llm, db = fake_agent([bad, GOOD_SQL],
                         db_rules={"status =": Exception('column "status" does not exist\nLINE 1')})
    state = ask("How many orders?", use_retrieval=False)

    assert state["attempts"] == 2 and state["error"] is None
    assert state["history"][0] == {"sql": bad, "error": 'column "status" does not exist'}
    # the retry prompt shows the model its failed SQL and the exact error
    fix_prompt = llm.sql_calls[1][-1]["content"]
    assert bad in fix_prompt and 'column "status" does not exist' in fix_prompt


def test_unsafe_sql_is_blocked_before_the_database(fake_agent):
    llm, db = fake_agent(["DELETE FROM olist.orders", GOOD_SQL])
    state = ask("Delete all orders", use_retrieval=False)

    assert state["attempts"] == 2
    assert "Only SELECT" in state["history"][0]["error"]
    assert db.executed == [GOOD_SQL]          # the DELETE never reached the database


def test_gives_up_after_max_attempts(fake_agent):
    llm, db = fake_agent(["SELECT * FROM olist.unknown_table"])
    state = ask("Something impossible", use_retrieval=False)

    assert state["attempts"] == MAX_ATTEMPTS
    assert len(llm.sql_calls) == MAX_ATTEMPTS
    assert "Unknown table" in state["error"]
    assert state["answer"].startswith("Sorry")
    assert db.executed == []
    assert llm.answer_calls == []             # no LLM call wasted on explaining a failure


def test_unanswerable_question_is_refused_without_explaining(fake_agent):
    llm, _ = fake_agent(["SELECT 'UNANSWERABLE' AS error"])
    state = ask("What will the weather be tomorrow?", use_retrieval=False)

    assert "can't be answered" in state["answer"]
    assert llm.answer_calls == []


def test_explain_false_skips_the_answer_llm_call(fake_agent):
    llm, _ = fake_agent([GOOD_SQL])
    state = ask("How many orders?", use_retrieval=False, explain=False)
    assert state["answer"] == "" and llm.answer_calls == []


def test_follow_up_sends_previous_turn_to_the_llm(fake_agent):
    llm, _ = fake_agent([GOOD_SQL + " WHERE EXTRACT(YEAR FROM order_purchase_timestamp) = 2018"])
    context = [{"question": "How many orders?", "sql": GOOD_SQL}]
    ask("now only for 2018", use_retrieval=False, context=context)

    roles = [(m["role"], m["content"]) for m in llm.sql_calls[0][1:]]
    assert roles == [("user", "How many orders?"), ("assistant", GOOD_SQL),
                     ("user", "now only for 2018")]


def test_context_is_capped(fake_agent):
    llm, _ = fake_agent([GOOD_SQL])
    context = [{"question": f"q{i}", "sql": GOOD_SQL} for i in range(5)]
    ask("and now?", use_retrieval=False, context=context)
    user_turns = [m["content"] for m in llm.sql_calls[0] if m["role"] == "user"]
    assert user_turns == ["q3", "q4", "and now?"]


def test_retrieval_failure_falls_back_to_full_schema(fake_agent, monkeypatch):
    fake_agent([GOOD_SQL])

    def broken(question):
        raise RuntimeError("index missing")
    monkeypatch.setattr("app.retrieval.retriever.retrieve_tables", broken)

    state = ask("How many orders?", use_retrieval=True)
    assert state["tables"] == [] and state["join_hints"] is None
    assert state["answer"] == "There were 42 orders."


def test_stream_reports_each_node_in_order(fake_agent):
    bad = "SELECT nope FROM olist.orders"
    fake_agent([bad, GOOD_SQL], db_rules={"nope": Exception('column "nope" does not exist')})

    steps = list(stream_ask("How many orders?", use_retrieval=False))
    assert [node for node, _ in steps] == [
        "load_schema", "generate", "validate", "execute",   # attempt 1 fails at execute
        "generate", "validate", "execute", "answer",        # attempt 2 succeeds
    ]
    final = steps[-1][1]
    assert isinstance(final["result"], pd.DataFrame) and final["attempts"] == 2
