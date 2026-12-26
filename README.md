# QueryNova AI — Data Analyst Agent

[![CI](https://github.com/saloniasthana/Querynova-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/saloniasthana/Querynova-AI/actions/workflows/ci.yml)

Ask business questions in plain English. QueryNova writes the SQL, checks it, runs it
on a read-only PostgreSQL database, fixes its own mistakes, and answers with numbers,
a chart and the exact query it used.

> *"Top 3 product categories by revenue in 2018"* → health_beauty led with R$ 772,238 …
> plus a bar chart, the result table and the SQL.

**Stack:** Python 3.11 · LangGraph · Groq (`gpt-oss-120b`) · PostgreSQL (Neon) · SQLAlchemy ·
sqlglot · FAISS + fastembed · Streamlit · Plotly · pytest · Docker · GitHub Actions

## Results

Measured on 50 hand-written questions with gold SQL ([full report](evals/REPORT.md)):

| Metric | Result |
|---|---:|
| Execution accuracy (agent with retrieval) | **96%** (48/50) |
| Correct on first attempt | 94% |
| Schema retrieval recall | **100%** (46/46 answerable questions) |
| Tables sent to the LLM | 2.2 of 8 on average |
| Avg prompt tokens | 630 |
| Latency p50 / p95 | 7.1 s / 9.2 s |

By difficulty: easy 18/18 · medium 15/16 · hard 8/8 · follow-up 4/4 · unanswerable 3/4.
On an earlier 15-question set, retrieval beat sending the full schema: 100% vs 93%
accuracy with 27% fewer prompt tokens.

The questions cover easy, medium and hard queries, follow-ups ("now only for 2018") and
out-of-scope questions the agent must refuse. A result counts as correct only when the
returned data matches the gold query's data. Matching SQL text is not enough.

## How it works

```
question
  → load_schema   hybrid retrieval: FAISS (semantic) + keywords + join expansion + category values
  → generate      Groq LLM writes PostgreSQL (business rules + previous turns in the prompt)
  → validate      sqlglot: one read-only SELECT, olist schema, known tables only
  → execute       read-only database role, 15 s timeout, max 1,000 rows
  → answer        plain-English explanation
  (validation or database errors loop back to generate with the error, max 3 attempts)
```

Read the [architecture notes](docs/architecture.md) for each step and the design decisions.

**Key design decisions**

- **Schema retrieval instead of the whole schema.** The LLM sees only the tables it needs.
  This means fewer tokens and fewer wrong joins. Keyword matching backs up embeddings, and
  join expansion adds the tables in between.
- **Value linking.** Real category names from the database go into the prompt, so
  "furniture" becomes `furniture_decor` instead of a guessed value that silently returns nothing.
- **Self-correction.** The exact sqlglot or PostgreSQL error is fed back to the model.
- **Defence in depth.** Prompt rules, then a SQL parser, then a read-only database role,
  then timeouts and row limits. Any one layer can fail without data being changed.
- **Rule-based charts.** Charts are chosen from the result's shape: fast, free and
  predictable, with no extra LLM call.
- **Tested without the network.** A fake LLM and a fake database make the agent's control
  flow testable on every push.

## Quick start

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
copy .env.example .env                    # then fill in your values
```

### Load the Olist dataset

1. Download the *Brazilian E-Commerce Public Dataset by Olist* from Kaggle.
2. Extract the CSVs into `data/raw/`. The geolocation file isn't needed.
3. Load the data: `python data/load_olist.py`
4. Create the agent's read-only user: `python data/create_readonly_user.py`

### Run

```powershell
python -m app.retrieval.build_index       # build the FAISS schema index (once, or after editing the YAML)
streamlit run app/ui/streamlit_app.py     # web app -> http://localhost:8501
python -m app.main                        # terminal version (interactive, follow-ups work)
python -m app.main "Top 5 categories by revenue"
```

### Run with Docker

```powershell
docker compose up --build                 # reads .env -> http://localhost:8501
```

The image contains the embedding model, runs as a non-root user and receives secrets
only at runtime. Read [deployment](docs/deployment.md) for Streamlit Community Cloud and
container hosts.

## Web app

- **Chat:** a plain-English answer and an automatic chart (metric, line, bar or scatter).
  Below it are the result table with a CSV download and the SQL, with the tables used and
  any self-correction attempts. Progress shows live for each agent step.
- **Follow-ups:** "now only for 2018" reuses the previous question and its SQL.
- **Dashboard:** fixed KPIs (revenue, orders, customers, rating, late deliveries) and
  standard charts from trusted, cached SQL. No LLM is involved.

## Test and evaluate

```powershell
python -m pytest -m "not integration"     # unit tests: fake LLM + DB, no network (what CI runs)
python -m pytest -m integration           # real database: tables, read-only role, gold SQL
ruff check .                              # lint
python -m evals.run_eval --retrieval-only # retrieval recall, no LLM calls
python -m evals.run_eval --mode retrieval # agent accuracy with retrieval
python -m evals.run_eval                  # full schema vs retrieval (uses 2x the LLM quota)
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs lint, unit tests and a
Docker build on every push. It also runs the integration tests when the repository has a
`DATABASE_URL` secret.

## Project structure

```
app/
  agent/        LangGraph graph, nodes, prompts, SQL generator, sqlglot validator
  retrieval/    schema catalog, embeddings, FAISS index, hybrid retriever
  db/           SQLAlchemy engine and schema reader
  ui/           Streamlit chat, dashboard, helpers
  utils/        rule-based charts
data/           loaders, read-only role setup, schema_descriptions.yaml
evals/          50 gold-SQL questions, evaluation script, report
tests/          unit and integration tests
docs/           architecture, deployment
```

## Limitations and next steps

- The Olist data is anonymised: there are no product or seller names, so answers describe
  them by category, city and state.
- Accuracy is measured on 50 questions. A larger, more varied set would give tighter numbers.
- Known failure: asked for a *profit margin*, which the data can't support (there are no
  product costs), the model invented a definition instead of refusing.
- The Groq free tier allows about 100 requests a day for this model, and one question uses
  about 2. A public demo should set `MAX_QUESTIONS_PER_SESSION`, and the two eval modes are
  best run on different days.
- Possible next steps:
  - result caching for repeated questions
  - a SQL explanation mode
  - user feedback (👍 / 👎) stored for future evals
  - support for other databases through SQLAlchemy dialects
