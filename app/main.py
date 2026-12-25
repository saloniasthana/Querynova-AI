"""QueryNova AI - terminal version.

Run from the project root:
    python -m app.main                       # interactive
    python -m app.main "How many orders?"    # one question
"""
import sys

import pandas as pd

from app.agent.graph import ask

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)


def show(question: str) -> None:
    print(f"\nQuestion: {question}")
    state = ask(question)
    print(f"Tables used: {', '.join(state.get('tables') or ['(full schema)'])}")

    history = state.get("history", [])
    for i, step in enumerate(history, start=1):
        if step["error"]:
            print(f"\nAttempt {i} failed: {step['error']}\n  SQL: {step['sql']}")

    print(f"\nSQL (attempt {state.get('attempts')}):\n{state.get('sql')}")

    df = state.get("result")
    if df is not None and not state.get("error"):
        print(f"\nResult ({len(df)} rows):")
        print(df.head(20).to_string(index=False) if not df.empty else "(no rows)")

    print(f"\nAnswer: {state.get('answer')}")


def main() -> None:
    # Windows consoles can choke on characters like curly quotes in LLM output
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
        return

    print("QueryNova AI - ask a question about the Olist data (type 'exit' to quit)")
    while True:
        question = input("\n> ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        if question:
            show(question)


if __name__ == "__main__":
    main()
