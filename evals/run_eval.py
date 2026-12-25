"""Evaluate schema retrieval and SQL accuracy.

    python -m evals.run_eval                 # retrieval recall + agent: full schema vs retrieval
    python -m evals.run_eval --retrieval-only    # fast, no LLM calls

Metrics
- Retrieval recall: did the retriever return every table the gold SQL needs?
- Execution accuracy: does the agent's result match the gold SQL's result?
  Match rule: same row count, and every gold column's values appear (order-insensitive)
  in some column of the agent's result - so extra descriptive columns are allowed.
- Prompt tokens: real token counts reported by Groq.
"""
import json
import sys
import time
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from app.agent import llm
from app.agent.graph import ask
from app.db.connection import run_query
from app.retrieval.retriever import retrieve_tables

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS = EVAL_DIR / "questions.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
TOTAL_TABLES = 8


def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _norm(value):
    if isinstance(value, (float, Decimal)):
        return round(float(value), 1)
    if hasattr(value, "item"):          # numpy scalars
        return _norm(value.item())
    return value


def results_match(gold, pred) -> bool:
    if pred is None or len(gold) != len(pred):
        return False
    pred_columns = [sorted(map(str, map(_norm, pred[c]))) for c in pred.columns]
    return all(sorted(map(str, map(_norm, gold[c]))) in pred_columns for c in gold.columns)


def eval_retrieval(questions: list[dict]) -> dict:
    print("\n=== Retrieval recall (no LLM) ===")
    hits, sizes = 0, []
    for q in questions:
        got = retrieve_tables(q["question"]).tables
        missing = sorted(set(q["tables"]) - set(got))
        hits += not missing
        sizes.append(len(got))
        mark = "OK  " if not missing else "MISS"
        print(f"{mark} {q['id']} {len(got)} tables  {'missing ' + str(missing) if missing else ''}")
    summary = {"recall": hits / len(questions),
               "avg_tables": sum(sizes) / len(sizes), "total_tables": TOTAL_TABLES}
    print(f"Recall {hits}/{len(questions)} = {summary['recall']:.0%} | "
          f"avg {summary['avg_tables']:.1f} of {TOTAL_TABLES} tables sent")
    return summary


def eval_agent(questions: list[dict], use_retrieval: bool) -> dict:
    mode = "retrieval" if use_retrieval else "full schema"
    print(f"\n=== Agent: {mode} ===")
    rows = []
    for q in questions:
        gold = run_query(q["gold_sql"])
        llm.USAGE.clear()
        start = time.time()
        try:
            state = ask(q["question"], use_retrieval=use_retrieval, explain=False)
            pred = state.get("result") if not state.get("error") else None
            attempts, sql = state.get("attempts", 0), state.get("sql", "")
        except Exception as exc:
            pred, attempts, sql = None, 0, f"ERROR {exc.__class__.__name__}: {exc}"
        ok = results_match(gold, pred)
        first_prompt = llm.USAGE[0]["prompt"] if llm.USAGE else 0
        rows.append({"id": q["id"], "correct": ok, "attempts": attempts,
                     "prompt_tokens": first_prompt,
                     "total_tokens": sum(u["prompt"] + u["completion"] for u in llm.USAGE),
                     "seconds": round(time.time() - start, 1), "sql": sql})
        print(f"{'PASS' if ok else 'FAIL'} {q['id']} attempts={attempts} "
              f"prompt_tokens={first_prompt} ({rows[-1]['seconds']}s)")

    n = len(rows)
    summary = {
        "accuracy": sum(r["correct"] for r in rows) / n,
        "avg_prompt_tokens": sum(r["prompt_tokens"] for r in rows) / n,
        "avg_total_tokens": sum(r["total_tokens"] for r in rows) / n,
        "avg_attempts": sum(r["attempts"] for r in rows) / n,
        "avg_seconds": sum(r["seconds"] for r in rows) / n,
    }
    print(f"Accuracy {summary['accuracy']:.0%} | avg prompt tokens "
          f"{summary['avg_prompt_tokens']:.0f} | avg attempts {summary['avg_attempts']:.2f}")
    return {"summary": summary, "rows": rows}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    questions = load_questions()
    report = {"date": datetime.now().isoformat(timespec="seconds"),
              "questions": len(questions),
              "retrieval": eval_retrieval(questions)}

    if "--retrieval-only" not in sys.argv:
        report["full_schema"] = eval_agent(questions, use_retrieval=False)
        report["with_retrieval"] = eval_agent(questions, use_retrieval=True)

        full, retr = report["full_schema"]["summary"], report["with_retrieval"]["summary"]
        saved = 1 - retr["avg_prompt_tokens"] / full["avg_prompt_tokens"]
        print("\n=== Comparison ===")
        print(f"{'':<14}{'full schema':>14}{'retrieval':>14}")
        print(f"{'accuracy':<14}{full['accuracy']:>14.0%}{retr['accuracy']:>14.0%}")
        print(f"{'prompt tokens':<14}{full['avg_prompt_tokens']:>14.0f}{retr['avg_prompt_tokens']:>14.0f}")
        print(f"{'attempts':<14}{full['avg_attempts']:>14.2f}{retr['avg_attempts']:>14.2f}")
        print(f"Prompt tokens saved by retrieval: {saved:.0%}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved {out.relative_to(EVAL_DIR.parent)}")


if __name__ == "__main__":
    main()
