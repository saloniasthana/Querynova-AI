"""Evaluate schema retrieval and SQL accuracy.

    python -m evals.run_eval                       # retrieval recall + agent in both modes
    python -m evals.run_eval --mode retrieval      # agent with retrieval only (half the LLM calls)
    python -m evals.run_eval --retrieval-only      # fast, no LLM calls
    python -m evals.run_eval --ids q01,q13         # a few questions only

Metrics
- Retrieval recall: did the retriever return every table the gold SQL needs?
- Execution accuracy: does the agent's result match the gold SQL's result?
  Match rule: same row count, and every gold column's values appear (order-insensitive)
  in some column of the agent's result - so extra descriptive columns are allowed.
  Unanswerable questions pass only if the agent refuses (gold = 'UNANSWERABLE').
- First-attempt accuracy: correct without needing self-correction.
- Prompt tokens (real counts from Groq), attempts and latency (p50 / p95).

Writes evals/results/eval_<timestamp>.json and evals/REPORT.md. The report takes the latest
*complete* run of each mode, so the two modes can be run on different days: the Groq free
tier allows ~100 requests a day and one mode needs ~50. A run that hits the rate limit
stops early and is not counted.
"""
import argparse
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
REPORT = EVAL_DIR / "REPORT.md"
TOTAL_TABLES = 8
DIFFICULTIES = ["easy", "medium", "hard", "follow_up", "unanswerable"]


def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _norm(value):
    if isinstance(value, (float, Decimal)):
        if value == int(value):           # EXTRACT(YEAR ...) gives Decimal('2016'): same as 2016
            return int(value)
        return round(float(value), 1)
    if hasattr(value, "item"):          # numpy scalars
        return _norm(value.item())
    return value


def results_match(gold, pred) -> bool:
    if pred is None or len(gold) != len(pred):
        return False
    pred_columns = [sorted(map(str, map(_norm, pred[c]))) for c in pred.columns]
    return all(sorted(map(str, map(_norm, gold[c]))) in pred_columns for c in gold.columns)


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(p * (len(ordered) - 1)))] if ordered else 0.0


def retrieval_question(q: dict) -> str:
    """What the schema node searches with: a follow-up is combined with its previous turn."""
    previous = [turn["question"] for turn in q.get("context", [])[-1:]]
    return " ".join(previous + [q["question"]])


def eval_retrieval(questions: list[dict]) -> dict:
    print("\n=== Retrieval recall (no LLM) ===")
    hits, sizes = 0, []
    answerable = [q for q in questions if q["tables"]]
    for q in answerable:
        got = retrieve_tables(retrieval_question(q)).tables
        missing = sorted(set(q["tables"]) - set(got))
        hits += not missing
        sizes.append(len(got))
        mark = "OK  " if not missing else "MISS"
        print(f"{mark} {q['id']} {len(got)} tables  {'missing ' + str(missing) if missing else ''}")
    summary = {"recall": hits / len(answerable), "questions": len(answerable),
               "avg_tables": sum(sizes) / len(sizes), "total_tables": TOTAL_TABLES}
    print(f"Recall {hits}/{len(answerable)} = {summary['recall']:.0%} | "
          f"avg {summary['avg_tables']:.1f} of {TOTAL_TABLES} tables sent")
    return summary


def eval_agent(questions: list[dict], use_retrieval: bool) -> dict:
    mode = "retrieval" if use_retrieval else "full schema"
    print(f"\n=== Agent: {mode} ===")
    rows, complete = [], True
    for q in questions:
        gold = run_query(q["gold_sql"])
        llm.USAGE.clear()
        start = time.time()
        try:
            state = ask(q["question"], use_retrieval=use_retrieval, explain=False,
                        context=q.get("context"))
            pred = state.get("result") if not state.get("error") else None
            attempts, sql = state.get("attempts", 0), state.get("sql", "")
        except Exception as exc:
            if exc.__class__.__name__ == "RateLimitError":
                # Quota exhausted: the remaining questions say nothing about accuracy
                print(f"\nStopped at {q['id']}: Groq rate limit reached. Run this mode "
                      "again later; this partial run won't be used in the report.")
                complete = False
                break
            pred, attempts, sql = None, 0, f"ERROR {exc.__class__.__name__}: {exc}"
        ok = results_match(gold, pred)
        first_prompt = llm.USAGE[0]["prompt"] if llm.USAGE else 0
        rows.append({"id": q["id"], "difficulty": q["difficulty"], "correct": ok,
                     "attempts": attempts, "prompt_tokens": first_prompt,
                     "total_tokens": sum(u["prompt"] + u["completion"] for u in llm.USAGE),
                     "seconds": round(time.time() - start, 1), "sql": sql})
        print(f"{'PASS' if ok else 'FAIL'} {q['id']} [{q['difficulty']}] attempts={attempts} "
              f"prompt_tokens={first_prompt} ({rows[-1]['seconds']}s)")

    n = max(len(rows), 1)
    seconds = [r["seconds"] for r in rows]
    summary = {
        "accuracy": sum(r["correct"] for r in rows) / n,
        "first_attempt_accuracy": sum(r["correct"] and r["attempts"] == 1 for r in rows) / n,
        "retry_rate": sum(r["attempts"] > 1 for r in rows) / n,
        "avg_prompt_tokens": sum(r["prompt_tokens"] for r in rows) / n,
        "avg_total_tokens": sum(r["total_tokens"] for r in rows) / n,
        "avg_attempts": sum(r["attempts"] for r in rows) / n,
        "p50_seconds": percentile(seconds, 0.5),
        "p95_seconds": percentile(seconds, 0.95),
        "by_difficulty": {
            d: {"correct": sum(r["correct"] for r in rows if r["difficulty"] == d),
                "total": sum(r["difficulty"] == d for r in rows)}
            for d in DIFFICULTIES if any(r["difficulty"] == d for r in rows)
        },
    }
    print(f"Accuracy {summary['accuracy']:.0%} | first attempt "
          f"{summary['first_attempt_accuracy']:.0%} | avg prompt tokens "
          f"{summary['avg_prompt_tokens']:.0f} | p50 {summary['p50_seconds']}s")
    return {"summary": summary, "rows": rows, "complete": complete,
            "date": datetime.now().isoformat(timespec="seconds")}


MODES = (("full_schema", "Full schema"), ("with_retrieval", "Retrieval"))


def _is_complete(run: dict, n_questions: int) -> bool:
    if run.get("complete") is False or len(run.get("rows", [])) != n_questions:
        return False
    return not any(r["sql"].startswith("ERROR RateLimitError") for r in run["rows"])


def latest_complete_runs(n_questions: int) -> dict:
    """Newest complete result per mode across evals/results/ (runs may be on different days)."""
    found: dict = {}
    for path in sorted(RESULTS_DIR.glob("eval_*.json"), reverse=True):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("questions") != n_questions or saved.get("partial"):
            continue
        found.setdefault("retrieval", saved["retrieval"])
        found.setdefault("model", saved.get("model", ""))
        for mode, _ in MODES:
            if mode in saved and mode not in found and _is_complete(saved[mode], n_questions):
                found[mode] = {**saved[mode], "date": saved[mode].get("date", saved["date"])}
    return found


def write_report(n_questions: int) -> None:
    """Human-readable summary of the latest complete runs (linked from the README)."""
    report = latest_complete_runs(n_questions)
    modes = [(name, label) for name, label in MODES if name in report]
    r = report["retrieval"]
    runs = " · ".join(f"{label}: {report[name]['date'][:10]}" for name, label in modes)
    lines = [
        "# Evaluation report",
        "",
        f"{n_questions} questions · model `{report['model']}` · runs: {runs or 'none yet'}",
        "",
        "Generated by `python -m evals.run_eval`. Questions: `evals/questions.jsonl`.",
        "",
        "## Schema retrieval (no LLM)",
        "",
        f"- Recall: **{r['recall']:.0%}** ({r['questions']} answerable questions) - "
        "every table the gold SQL needs was retrieved",
        f"- Tables sent to the LLM: **{r['avg_tables']:.1f} of {r['total_tables']}** on average",
    ]
    if modes:
        s = {name: report[name]["summary"] for name, _ in modes}
        header = "| Metric | " + " | ".join(label for _, label in modes) + " |"
        lines += ["", "## Agent accuracy", "", header,
                  "|---|" + "---:|" * len(modes)]

        def row(title, fn):
            lines.append(f"| {title} | " + " | ".join(fn(s[name]) for name, _ in modes) + " |")

        row("Execution accuracy", lambda x: f"**{x['accuracy']:.0%}**")
        row("Correct on first attempt", lambda x: f"{x['first_attempt_accuracy']:.0%}")
        row("Needed self-correction", lambda x: f"{x['retry_rate']:.0%}")
        row("Avg prompt tokens", lambda x: f"{x['avg_prompt_tokens']:.0f}")
        row("Avg attempts", lambda x: f"{x['avg_attempts']:.2f}")
        row("Latency p50 / p95", lambda x: f"{x['p50_seconds']:.1f}s / {x['p95_seconds']:.1f}s")
        for d in DIFFICULTIES:
            if all(d in s[name]["by_difficulty"] for name, _ in modes):
                row(f"&nbsp;&nbsp;{d.replace('_', '-')}", lambda x, d=d: "{correct}/{total}".format(
                    **x["by_difficulty"][d]))

        failures = [(label, row_) for name, label in modes
                    for row_ in report[name]["rows"] if not row_["correct"]]
        lines += ["", "## Failures", ""]
        if failures:
            lines += [f"- {label} · `{f['id']}` [{f['difficulty']}] after {f['attempts']} "
                      f"attempt(s): `{f['sql'][:160]}`" for label, f in failures]
        else:
            lines.append("None.")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--retrieval-only", action="store_true", help="no LLM calls")
    parser.add_argument("--mode", choices=["both", "retrieval", "full"], default="both")
    parser.add_argument("--ids", help="comma-separated question ids, e.g. q01,q13")
    args = parser.parse_args()

    from app import config

    questions = load_questions()
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q["id"] in wanted]
    report = {"date": datetime.now().isoformat(timespec="seconds"),
              "model": config.GROQ_MODEL, "questions": len(questions),
              "retrieval": eval_retrieval(questions)}

    if not args.retrieval_only:
        if args.mode in ("both", "full"):
            report["full_schema"] = eval_agent(questions, use_retrieval=False)
        if args.mode in ("both", "retrieval"):
            report["with_retrieval"] = eval_agent(questions, use_retrieval=True)

    if all(report.get(m, {}).get("complete") for m in ("full_schema", "with_retrieval")):
        full, retr = report["full_schema"]["summary"], report["with_retrieval"]["summary"]
        saved = 1 - retr["avg_prompt_tokens"] / full["avg_prompt_tokens"]
        print("\n=== Comparison ===")
        print(f"{'':<14}{'full schema':>14}{'retrieval':>14}")
        print(f"{'accuracy':<14}{full['accuracy']:>14.0%}{retr['accuracy']:>14.0%}")
        print(f"{'prompt tokens':<14}{full['avg_prompt_tokens']:>14.0f}{retr['avg_prompt_tokens']:>14.0f}")
        print(f"{'attempts':<14}{full['avg_attempts']:>14.2f}{retr['avg_attempts']:>14.2f}")
        print(f"Prompt tokens saved by retrieval: {saved:.0%}")

    RESULTS_DIR.mkdir(exist_ok=True)
    report["partial"] = bool(args.ids)    # a few questions only: never used in the report
    out = RESULTS_DIR / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    if not args.ids:
        write_report(len(questions))
        print(f"Report: {REPORT.relative_to(EVAL_DIR.parent)}")
    print(f"\nSaved {out.relative_to(EVAL_DIR.parent)}")


if __name__ == "__main__":
    main()
