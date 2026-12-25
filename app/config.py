"""Central configuration: every setting is read from .env in one place."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Read-only connection used by the agent (never the owner URL)
DATABASE_URL = os.getenv("DATABASE_URL", "")
DB_SCHEMA = "olist"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "")

# Safety limit: never pull more than this many rows into memory
MAX_RESULT_ROWS = 1000


def require(name: str, value: str) -> str:
    """Fail early with a clear message if a setting is missing."""
    if not value:
        raise RuntimeError(f"{name} is missing in .env")
    return value
