# QueryNova AI — Data Analyst Agent

Ask business questions in plain English; the agent generates SQL, runs it on PostgreSQL, and returns the answer.

**Stack:** Python 3.11 · Groq LLM · Neon PostgreSQL · SQLAlchemy · LangGraph · sqlglot · FAISS + fastembed · (later) Streamlit, Plotly

## How it works

```
question
  -> load_schema   hybrid retrieval: FAISS (semantic) + keywords + join expansion + category values
  -> generate      Groq LLM writes PostgreSQL
  -> validate      sqlglot: one read-only SELECT, known tables only
  -> execute       read-only database role (15 s timeout)
  -> answer        plain-English explanation
  (validation / database errors loop back to generate, max 3 attempts)
```

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then fill in your values
```

## Load the Olist dataset

1. Download the *Brazilian E-Commerce Public Dataset by Olist* from Kaggle.
2. Extract the CSVs into `data/raw/` (geolocation file not needed).
3. Run: `python data/load_olist.py`
4. Create the agent's read-only user: `python data/create_readonly_user.py`

## Run

```powershell
python -m app.retrieval.build_index      # build the FAISS schema index (once, or after editing the YAML)
python -m app.main                       # interactive
python -m app.main "Top 5 categories by revenue"
```

## Test and evaluate

```powershell
python -m pytest -q                      # unit tests (validator, retriever)
python -m evals.run_eval --retrieval-only    # retrieval recall, no LLM calls
python -m evals.run_eval                 # accuracy + tokens: full schema vs retrieval
```

Latest eval (15 questions): retrieval recall 100%, avg 2.1 of 8 tables sent;
accuracy 93% with the full schema vs 100% with retrieval; 27% fewer prompt tokens.
