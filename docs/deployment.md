# Deployment

The app needs three settings at runtime. Never commit them; each host has its own
secrets store.

| Setting | Value |
|---|---|
| `DATABASE_URL` | The **read-only** Neon URL (`querynova_reader`), never the owner URL |
| `GROQ_API_KEY` | Your Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` |
| `MAX_QUESTIONS_PER_SESSION` | Optional. Use `20` for a public demo; `0` means unlimited |

The data already lives in Neon (cloud PostgreSQL), so deploying only means running the app.
On first start the app builds the FAISS index (a few seconds) and the image already
contains the embedding model.

## Option A: Streamlit Community Cloud (free, recommended)

1. Push the repository to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and choose **Create app**.
3. Fill in the form:
   - Repository: `saloniasthana/Querynova-AI`
   - Branch: `main`
   - Main file path: `app/ui/streamlit_app.py`
4. Under **Advanced settings**, choose **Python 3.11** and paste the secrets in TOML format:

   ```toml
   DATABASE_URL = "postgresql://querynova_reader:...@...neon.tech/...?sslmode=require"
   GROQ_API_KEY = "gsk_..."
   GROQ_MODEL = "openai/gpt-oss-120b"
   MAX_QUESTIONS_PER_SESSION = "20"
   ```

   Top-level secrets are also exposed as environment variables, which is how `app/config.py`
   reads them. No code change is needed.
5. Choose **Deploy**. The first build installs `requirements.txt` and takes a few minutes.
   Later pushes to `main` redeploy automatically.

## Option B: Docker (any host)

```powershell
docker compose up --build            # local: reads values from .env -> http://localhost:8501
```

For a container host (Render, Railway, Google Cloud Run, Hugging Face Spaces with the
Docker SDK), point it at the repository's `Dockerfile` and set the settings above as
environment variables or secrets. The image listens on `$PORT` when the host sets it,
otherwise on 8501, and has a health check at `/_stcore/health`.

## CI secret (optional)

The GitHub Actions workflow runs lint, unit tests and a Docker build on every push without
any secrets. To also run the integration tests against Neon, add a repository secret:
**Settings → Secrets and variables → Actions → New repository secret**, name
`DATABASE_URL`, value the read-only URL.

## After deploying: checklist

- [ ] The dashboard tab shows the five KPIs (revenue R$ 13.59 M, 99,441 orders).
- [ ] One example question returns an answer, a chart and the SQL.
- [ ] The sidebar shows "Questions left this session" (when the limit is set).
- [ ] The Groq usage page shows the demo's calls, and the daily limit isn't close.
