"""Build the FAISS index of table descriptions + value keywords.

    python -m app.retrieval.build_index

Re-run whenever data/schema_descriptions.yaml (or the category list) changes.
"""
import json
import time

import faiss

from app import config
from app.retrieval.catalog import load_catalog
from app.retrieval.embeddings import MODEL_NAME, embed

INDEX_DIR = config.PROJECT_ROOT / "vectorstore"
INDEX_FILE = INDEX_DIR / "schema.faiss"
META_FILE = INDEX_DIR / "schema_meta.json"

# Words in category names that are too generic to point at the products table
GENERIC_WORDS = {"general", "interest", "stuff", "place", "market", "supplies",
                 "services", "business", "commerce", "industry", "small", "fixed"}


def category_values() -> list[str]:
    """Real English category names, e.g. ["furniture_decor", "toys", ...]."""
    from app.db.connection import (
        run_query,  # imported here: building needs the DB, retrieval doesn't
    )

    try:
        df = run_query("SELECT DISTINCT product_category_name_english AS c "
                       "FROM olist.product_category_translation ORDER BY 1")
    except Exception as exc:  # no DB -> index still works, just without value linking
        print(f"Warning: category values skipped ({exc.__class__.__name__})")
        return []
    return df["c"].dropna().tolist()


def value_words(values: list[str]) -> list[str]:
    """Value linking keywords: "furniture_decor" -> furniture, decor.

    A question like "How much was spent on furniture?" names a *value*, not a column,
    so neither the descriptions nor the schema keywords would point to products.
    """
    words = {w for name in values for w in name.split("_")}
    return sorted(w for w in words if len(w) >= 5 and w not in GENERIC_WORDS)


def build_index() -> None:
    start = time.time()
    catalog = load_catalog()
    documents, owners = [], []          # owners[i] = table that vector i belongs to
    for table in catalog.tables:
        for doc in catalog.documents(table):
            documents.append(doc)
            owners.append(table)

    vectors = embed(documents)
    index = faiss.IndexFlatIP(vectors.shape[1])   # exact search, cosine via inner product
    index.add(vectors)

    categories = category_values()
    value_keywords = {"products": value_words(categories)}

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))
    META_FILE.write_text(
        json.dumps({"model": MODEL_NAME, "owners": owners, "documents": documents,
                    "value_keywords": value_keywords,
                    "category_values": categories}, indent=2),
        encoding="utf-8",
    )
    print(f"Indexed {index.ntotal} vectors for {len(catalog.tables)} tables "
          f"({vectors.shape[1]}-dim) + {len(value_keywords['products'])} category keywords "
          f"in {time.time() - start:.1f}s -> {INDEX_FILE.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    build_index()
