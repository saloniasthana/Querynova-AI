"""Create (or reset) a read-only PostgreSQL role for the agent.

The agent executes LLM-generated SQL, so it must never connect as the owner.
This role can only SELECT from the `olist` schema, every transaction is
read-only, and queries are killed after 15 seconds.

Run from the project root (uses the owner URL, LOAD_DATABASE_URL):
    python data/create_readonly_user.py

It writes the reader's connection string to .env as DATABASE_URL.
"""
import os
import re
import secrets
import sys
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, make_url, text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
SCHEMA = "olist"
ROLE = "querynova_reader"

load_dotenv(ENV_FILE)
OWNER_URL = os.getenv("LOAD_DATABASE_URL")
if not OWNER_URL:
    sys.exit("ERROR: LOAD_DATABASE_URL is missing in .env")

owner_engine = create_engine(OWNER_URL, pool_pre_ping=True)
password = secrets.token_urlsafe(24)  # letters, digits, - and _ only


def create_role() -> None:
    with owner_engine.begin() as conn:
        owner = conn.execute(text("SELECT current_user")).scalar()
        exists = conn.execute(
            text("SELECT 1 FROM pg_roles WHERE rolname = :r"), {"r": ROLE}
        ).scalar()

        if exists:
            conn.execute(text(f"ALTER ROLE {ROLE} WITH LOGIN PASSWORD '{password}'"))
            print(f"Role '{ROLE}' existed: password reset.")
        else:
            conn.execute(text(f"CREATE ROLE {ROLE} WITH LOGIN PASSWORD '{password}'"))
            print(f"Role '{ROLE}' created.")

        conn.execute(text(f"GRANT USAGE ON SCHEMA {SCHEMA} TO {ROLE}"))
        conn.execute(text(f"GRANT SELECT ON ALL TABLES IN SCHEMA {SCHEMA} TO {ROLE}"))
        # Tables the owner creates later (e.g. re-running the loader) stay readable
        conn.execute(text(
            f"ALTER DEFAULT PRIVILEGES FOR ROLE {owner} IN SCHEMA {SCHEMA} "
            f"GRANT SELECT ON TABLES TO {ROLE}"
        ))
        conn.execute(text(f"ALTER ROLE {ROLE} SET default_transaction_read_only = on"))
        conn.execute(text(f"ALTER ROLE {ROLE} SET statement_timeout = '15s'"))
        conn.execute(text(f"ALTER ROLE {ROLE} SET search_path = {SCHEMA}"))
    print("Read-only permissions granted.")


def reader_url() -> str:
    url = make_url(OWNER_URL).set(username=ROLE, password=password)
    return url.render_as_string(hide_password=False)


def save_to_env(url: str) -> None:
    content = ENV_FILE.read_text(encoding="utf-8")
    line = f'DATABASE_URL="{url}"'
    if re.search(r"^DATABASE_URL=.*$", content, flags=re.M):
        content = re.sub(r"^DATABASE_URL=.*$", lambda _: line, content, flags=re.M)
    else:
        content = content.rstrip("\n") + (
            "\n\n# Neon PostgreSQL read-only role - used by the agent\n" + line + "\n"
        )
    ENV_FILE.write_text(content, encoding="utf-8")
    print("DATABASE_URL written to .env")


def verify(url: str) -> None:
    engine = create_engine(url)
    with engine.connect() as conn:
        n = conn.execute(text(f"SELECT COUNT(*) FROM {SCHEMA}.orders")).scalar()
        print(f"Reader can SELECT: olist.orders has {n:,} rows")
    try:
        with engine.begin() as conn:
            conn.execute(text(f"DELETE FROM {SCHEMA}.sellers WHERE false"))
        sys.exit("ERROR: reader was able to run DELETE - check permissions!")
    except Exception as exc:
        if isinstance(exc, SystemExit):
            raise
        print("Reader is blocked from writing (DELETE rejected) - correct.")


if __name__ == "__main__":
    create_role()
    url = reader_url()
    save_to_env(url)
    verify(url)
    print("\nRead-only user ready.")
