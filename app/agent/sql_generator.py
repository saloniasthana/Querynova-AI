"""Natural language -> SQL (first attempt and self-correction attempts)."""
import re

from app.agent.llm import chat
from app.agent.prompts import FIX_PROMPT, build_system_prompt


def clean_sql(raw: str) -> str:
    """Strip markdown fences / trailing semicolon the model may add anyway."""
    match = re.search(r"```(?:sql)?\s*(.*?)```", raw, flags=re.S | re.I)
    sql = match.group(1) if match else raw
    return sql.strip().rstrip(";").strip()


def generate_sql(
    question: str,
    schema: str,
    join_hints: str | None = None,
    previous_sql: str | None = None,
    error: str | None = None,
    error_kind: str = "Database",
    context: list[dict[str, str]] | None = None,
) -> str:
    messages = [{"role": "system", "content": build_system_prompt(schema, join_hints)}]
    # Conversation memory: earlier questions and the SQL that answered them, so a
    # follow-up like "now only for 2018" can modify the previous query
    for turn in context or []:
        messages += [{"role": "user", "content": turn["question"]},
                     {"role": "assistant", "content": turn["sql"]}]
    messages.append({"role": "user", "content": question})
    # Self-correction: show the model its own failed SQL and the exact error
    if previous_sql and error:
        messages += [
            {"role": "assistant", "content": previous_sql},
            {"role": "user", "content": FIX_PROMPT.format(
                sql=previous_sql, error=error, error_kind=error_kind.capitalize())},
        ]
    return clean_sql(chat(messages))
