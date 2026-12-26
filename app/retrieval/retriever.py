"""Question -> the tables the LLM needs (hybrid retrieval).

1. Dense (semantic) search: FAISS compares the question with every description /
   column / example vector; a table's score is its best-matching vector (max-sim).
   Tables within MARGIN of the best score are kept (a relative cut-off: absolute
   cosine values shift from question to question).
2. Lexical search: a table is also kept if the question contains one of its
   keywords ("seller", "categor", "2018" ...). Embeddings capture the main topic
   well but often drop the second concept of a two-concept question
   ("worst reviews by *category*"); keywords catch that.
3. Join expansion: add the tables needed to connect the selection (e.g. customers +
   products need orders and order_items in between) via shortest paths in the join graph.
4. Rules: always_with (products -> product_category_translation).

Missing a table breaks the SQL, an extra table only costs a few tokens,
so the settings lean towards recall.
"""
import json
import re
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache

import faiss

from app.retrieval.build_index import INDEX_FILE, META_FILE, build_index
from app.retrieval.catalog import load_catalog
from app.retrieval.embeddings import embed

MAX_SEMANTIC = 3        # at most this many tables from dense search
MARGIN = 0.05           # keep dense matches scoring >= best_score - MARGIN


@dataclass
class Retrieval:
    tables: list[str]                        # final tables, in a stable order
    scores: list[tuple[str, float]]          # dense score of every table, best first
    semantic: list[str] = field(default_factory=list)   # picked by FAISS
    keyword: list[str] = field(default_factory=list)    # picked by keywords
    added: list[str] = field(default_factory=list)      # added for joins / rules
    category_values: list[str] = field(default_factory=list)  # real values the question names


@lru_cache(maxsize=1)
def _load_index():
    if not INDEX_FILE.exists():
        build_index()
    index = faiss.read_index(str(INDEX_FILE))
    meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    return index, meta


@lru_cache(maxsize=1)
def _keyword_patterns() -> dict[str, re.Pattern]:
    """One regex per table; keywords match at the start of a word ("seller" ~ "sellers").

    Keywords = hand-written schema keywords (YAML) + value keywords (category names).
    """
    value_keywords = _load_index()[1].get("value_keywords", {})
    patterns = {}
    for table, info in load_catalog().tables.items():
        keywords = list(info.get("keywords", [])) + value_keywords.get(table, [])
        words = [re.escape(str(k).lower()) for k in keywords]
        if words:
            patterns[table] = re.compile(r"\b(" + "|".join(words) + ")", re.I)
    return patterns


def _join_graph() -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {}
    for a, b, _ in load_catalog().relationships:
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    return graph


def _shortest_path(graph, start: set[str], goal: str) -> list[str]:
    """BFS from any table already selected to `goal`; returns the tables on the path."""
    queue = deque([[t] for t in sorted(start)])
    seen = set(start)
    while queue:
        path = queue.popleft()
        if path[-1] == goal:
            return path
        for nxt in sorted(graph.get(path[-1], ())):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(path + [nxt])
    return [goal]


def dense_scores(question: str) -> list[tuple[str, float]]:
    index, meta = _load_index()
    owners = meta["owners"]
    scores, ids = index.search(embed([question], query=True), index.ntotal)
    best: dict[str, float] = {}
    for score, i in zip(scores[0], ids[0], strict=False):
        if i != -1 and owners[i] not in best:
            best[owners[i]] = float(score)   # results are sorted: first hit is the max
    return sorted(best.items(), key=lambda kv: kv[1], reverse=True)


def retrieve_tables(question: str) -> Retrieval:
    scores = dense_scores(question)
    top = scores[0][1]
    semantic = [t for t, s in scores[:MAX_SEMANTIC] if s >= top - MARGIN]
    keyword = [t for t, p in _keyword_patterns().items() if p.search(question)]

    picked = list(dict.fromkeys(semantic + keyword))   # union, order preserved

    # Connect the picked tables through the join graph
    graph = _join_graph()
    selected = [picked[0]]
    for table in picked[1:]:
        for step in _shortest_path(graph, set(selected), table):
            if step not in selected:
                selected.append(step)

    for table in list(selected):
        for extra in load_catalog().always_with.get(table, []):
            if extra not in selected:
                selected.append(extra)

    order = list(load_catalog().tables)
    final = sorted(selected, key=order.index)
    return Retrieval(
        tables=final,
        scores=scores,
        semantic=semantic,
        keyword=[t for t in keyword if t not in semantic],
        added=[t for t in final if t not in picked],
        category_values=matching_categories(question),
    )


def matching_categories(question: str) -> list[str]:
    """Real category names the question refers to: "furniture" -> furniture_decor, ...

    Without this the LLM guesses a value (= 'furniture') that doesn't exist,
    the query returns nothing, and the answer is confidently wrong.
    """
    from app.retrieval.build_index import value_words

    words = set(re.findall(r"[a-z]+", question.lower()))
    matches = []
    for name in _load_index()[1].get("category_values", []):
        parts = value_words([name])
        if any(w.startswith(p) or p.startswith(w) for w in words if len(w) >= 5 for p in parts):
            matches.append(name)
    return matches


def join_hints_for(tables: list[str]) -> str:
    chosen = set(tables)
    return "\n".join(
        f"- olist.{cond.replace(' = ', ' = olist.')}"
        for a, b, cond in load_catalog().relationships
        if a in chosen and b in chosen
    )
