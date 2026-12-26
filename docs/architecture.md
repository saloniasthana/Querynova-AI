# Architecture

QueryNova turns a business question into a validated, read-only SQL query, runs it on
PostgreSQL and explains the result. It has three parts: a one-time setup that loads the
data and builds a search index, a LangGraph agent that runs once per question, and the
interfaces (Streamlit web app and a terminal app).

```
 Browser (Streamlit)  /  Terminal (python -m app.main)
          │ question (+ previous turns for follow-ups)
          ▼
 ┌──────────────────────── LangGraph agent ────────────────────────┐
 │  load_schema → generate → validate → execute → answer           │
 │                   ▲          │ error     │ error                │
 │                   └──────────┴───────────┘  (max 3 attempts)    │
 │                                  └──────────→ give_up           │
 └───────┬──────────────────────┬─────────────────────┬────────────┘
         ▼                      ▼                     ▼
  Schema retrieval        Groq LLM               Neon PostgreSQL
  FAISS + keywords        gpt-oss-120b, T=0      olist schema, read-only role
```

## One-time setup

| Step | Script | Result |
|---|---|---|
| Load the Kaggle CSVs | `data/load_olist.py` (owner role) | 8 tables in schema `olist` (~550k rows) |
| Create the agent's database user | `data/create_readonly_user.py` | `querynova_reader`: SELECT only, 15 s statement timeout |
| Build the schema index | `python -m app.retrieval.build_index` | `vectorstore/schema.faiss` + `schema_meta.json` |

The index embeds table descriptions, column notes and example questions from
`data/schema_descriptions.yaml` (78 vectors, `BAAI/bge-small-en-v1.5`, 384 dimensions) and
stores the 71 real category names from the database for value linking.

## One question, step by step

The nodes share one `AgentState` dictionary (`app/agent/state.py`). Each node is a function
that reads the state and returns the fields it changes; LangGraph merges them and picks
the next node.

1. **`load_schema`** (`app/agent/nodes/schema_node.py`) chooses the tables the LLM will see:
   - **Dense search:** FAISS inner-product search over normalised vectors (cosine). A table's
     score is its best-matching vector; tables within 0.05 of the top score are kept (max 3).
   - **Keyword search:** schema keywords plus category words ("revenue" → `order_items`,
     "furniture" → `products`). This catches the second concept that embeddings often miss.
   - **Join expansion:** a breadth-first search over the join graph adds the tables in
     between (customers + products need orders and order_items).
   - **Rules:** `products` always brings `product_category_translation`.
   - **Value linking:** real category values that match the question go into the prompt,
     so the LLM writes `'furniture_decor'`, not a guessed `'furniture'`.
   - If retrieval fails for any reason, the full schema is used. Retrieval is an
     optimisation and never a point of failure.
2. **`generate`** (`app/agent/sql_generator.py`) asks the LLM for PostgreSQL. The prompt
   holds the selected schema, join conditions and business rules (revenue = `SUM(price)`,
   people = `customer_unique_id`, anonymised ids need descriptive columns). For follow-ups,
   the previous two questions and their SQL are sent as chat turns. On a retry, the failed
   SQL and the exact error are added.
3. **`validate`** (`app/agent/validator.py`) parses the SQL with sqlglot. It allows exactly
   one statement, only a query (SELECT / WITH / UNION), no write or DDL node anywhere, only
   the `olist` schema and only tables that exist.
4. **`execute`** (`app/agent/nodes/execute_node.py`) runs the SQL with the read-only role and
   returns at most 1,000 rows as a pandas DataFrame. Database errors (for example
   *column does not exist*) become the next retry's feedback.
5. **`answer`** (`app/agent/nodes/answer_node.py`) has the LLM explain up to 30 result rows in
   1–3 sentences (R$ amounts, short ids). If the model judged the question out of scope, it
   returned `SELECT 'UNANSWERABLE'`, and the agent declines without an explanation call.

Routing is done by conditional edges in `app/agent/graph.py`. After `validate` and after
`execute`, a success moves on; an error goes back to `generate` while attempts < 3, and
to `give_up` after that.

## Safety: defence in depth

| Layer | Stops |
|---|---|
| Prompt rules | The model is told to write a single SELECT |
| sqlglot validator | Writes or DDL, several statements, other schemas, unknown tables |
| Read-only database role | Any write that gets past the validator (`default_transaction_read_only`) |
| Statement timeout and row cap | Runaway queries (15 s) and huge results (1,000 rows) |
| Per-session question limit | Abuse of the shared LLM quota on a public demo (`MAX_QUESTIONS_PER_SESSION`) |

Two database users: the owner role loads data and is never given to the app; the
container and the cloud deployment only receive the read-only `DATABASE_URL`.

## Web app

- **Chat** (`app/ui/streamlit_app.py`) streams progress with
  `agent.stream(stream_mode="updates")`, one status line per node, and shows the answer,
  a chart, the result table (CSV download) and the SQL with every failed attempt.
- **Charts** (`app/utils/charts.py`) are chosen by rules, not the LLM, which keeps them
  fast, free and predictable:
  - one row of numbers → metric cards
  - time and a number → line chart
  - label and a number (≤ 30 rows) → bar chart
  - two numbers → scatter plot
  - anything else → table only
- **Dashboard** (`app/ui/dashboard.py`) runs fixed, trusted SQL for the KPIs and four
  charts, cached for an hour with `st.cache_data`. No LLM is involved.
- The embedding model and FAISS index are loaded once per server with `st.cache_resource`.

## Code map

```
app/
  config.py            settings from .env / environment variables
  db/                  engine + run_query (DataFrame), live schema text
  retrieval/           catalog (YAML), embeddings (fastembed), build_index, retriever
  agent/               state, llm (Groq + token usage), prompts, sql_generator, validator,
                       graph (LangGraph), nodes/ (one file per node)
  ui/                  streamlit_app, dashboard, helpers (pure, unit-tested)
  utils/charts.py      rule-based chart selection + Plotly styling
  main.py              terminal app
evals/                 50 gold-SQL questions, run_eval.py, REPORT.md
tests/                 unit tests (fake LLM and DB) + integration tests (real DB)
```

## Testing strategy

- **Unit tests** run without any network access. A fake LLM returns scripted SQL and a
  fake database returns DataFrames or raises errors, so the graph's control flow
  (retry, give up, refusal, follow-up memory, streaming order) is tested
  deterministically. CI runs these on every push.
- **Integration tests** (`-m integration`) use the real database: all tables exist, the
  role is really read-only, and every gold query runs.
- **Evaluation** (`evals/run_eval.py`) measures what tests can't: how often the LLM's SQL
  returns the right data. It compares execution results with gold SQL, not SQL text.
