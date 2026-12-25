# QueryNova AI — Data Analyst Agent

Ask business questions in plain English; the agent generates SQL, runs it on PostgreSQL, and returns the answer.

**Stack:** Python 3.11 · Groq LLM · Neon PostgreSQL · (later) LangGraph, FAISS, Streamlit, Plotly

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
