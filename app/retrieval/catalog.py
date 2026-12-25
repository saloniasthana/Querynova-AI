"""Load schema_descriptions.yaml: table descriptions, relationships and rules."""
from dataclasses import dataclass
from functools import lru_cache

import yaml

from app import config

DESCRIPTIONS_FILE = config.PROJECT_ROOT / "data" / "schema_descriptions.yaml"


@dataclass(frozen=True)
class Catalog:
    tables: dict            # {table: {"description", "columns", "examples"}}
    relationships: list     # [(table_a, table_b, join_condition), ...]
    always_with: dict       # {table: [tables to add with it]}

    def documents(self, table: str) -> list[str]:
        """Texts embedded for one table (multi-vector: one vector per text).

        Small, focused texts match questions much better than one long blob:
        "worst reviews by category" hits the products *column* about categories
        even though the products description is mostly about size and weight.
        """
        info = self.tables[table]
        readable = table.replace("_", " ")
        docs = [f"{readable}: {info['description'].strip()}"]
        docs += [f"{readable} {col.replace('_', ' ')}: {desc}"
                 for col, desc in info.get("columns", {}).items()]
        docs += [f"{readable}: {q}" for q in info.get("examples", [])]
        return docs


@lru_cache(maxsize=1)
def load_catalog() -> Catalog:
    raw = yaml.safe_load(DESCRIPTIONS_FILE.read_text(encoding="utf-8"))
    return Catalog(
        tables=raw["tables"],
        relationships=[tuple(r) for r in raw.get("relationships", [])],
        always_with=raw.get("always_with", {}),
    )
