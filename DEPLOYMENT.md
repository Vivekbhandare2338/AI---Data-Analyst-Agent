# Deployment Guide

> **Honesty note:** a local URL (`http://localhost:8501`) is not a public deployment.
> This project is *prepared* for the free hosts below; a public URL should only be
> claimed after you deploy and open it in a browser/incognito window yourself.

## Contents
1. [Local run](#1-local-run-windows)
2. [GitHub](#2-github-repository)
3. [Streamlit Community Cloud (primary)](#3-streamlit-community-cloud-primary)
4. [Hugging Face Spaces (alternative)](#4-hugging-face-spaces-alternative)
5. [AI in the cloud — important limitations](#5-ai-limitations-in-the-cloud)
6. [Free-tier limits & troubleshooting](#6-free-tier-limits--troubleshooting)

---

## 1. Local run (Windows)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Optional local AI: install Ollama from https://ollama.com/download, then `ollama pull llama3.2:3b`.

## 2. GitHub repository

```powershell
git init
git add .
git commit -m "AI-Powered Data Analyst Agent"
```

1. Create an empty repo on https://github.com/new (no README/.gitignore — this project provides them).
2. Connect and push:

```powershell
git branch -M main
git remote add origin https://github.com/<your-username>/<repo>.git
git push -u origin main
```

`.gitignore` already excludes `.venv/`, `__pycache__/`, `data/*.db`, `.env`, caches and uploads —
verify with `git status` before pushing. **Never commit secrets** (`.env`, API keys).

## 3. Streamlit Community Cloud (primary)

1. Go to https://share.streamlit.io/ and sign in with GitHub.
2. **New app** → select your repository, branch `main`, main file `app.py`.
3. Dependencies are installed automatically from `requirements.txt` (Python 3.10-compatible pins).
4. No secrets are required. (Optional *Advanced settings → Secrets*: only if you later point
   `OLLAMA_HOST` at a hosted OpenAI-compatible endpoint you control.)
5. Deploy, wait for the build, then open the public `*.streamlit.app` URL and test:
   load each sample dataset, run EDA/dashboard, train a model, export a report.
6. Watch **Manage app → Logs** if the build fails (common cause: a dependency version unavailable
   for the platform's Python — adjust pins in `requirements.txt`).

Official destinations: https://share.streamlit.io/ · docs: https://docs.streamlit.io/deploy/streamlit-community-cloud

## 4. Hugging Face Spaces (alternative)

1. Create a new **Space** at https://huggingface.co/spaces (SDK: **Streamlit**).
2. Push this repo's contents to the Space repo (`git remote add space https://huggingface.co/spaces/<you>/<space>`).
   For Streamlit Spaces the entry point is `app.py` and dependencies come from `requirements.txt`.
3. Add a `README.md` header for Spaces if prompted:

```yaml
---
title: AI Data Analyst Agent
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: app.py
---
```

4. Wait for the build, open the `*.hf.space` URL, and run the same smoke tests as above.
   Official docs: https://huggingface.co/docs/hub/spaces

## 5. AI limitations in the cloud

- **Ollama does not exist in the cloud.** Your laptop's `localhost:11434` is unreachable from
  Streamlit Cloud/HF Spaces, and free tiers cannot host a 2 GB local model. Do not try.
- In cloud mode the app shows **“AI offline”** and answers questions with its verified analytical
  tools (LangGraph routing + controlled computations) — numbers, charts, ML, forecasting and
  reports all work; only LLM *narration* is unavailable.
- To enable narration in the cloud you'd need an external LLM endpoint you control (set via
  Streamlit **Secrets** as `OLLAMA_HOST`/`OLLAMA_MODEL` pointing to an OpenAI-compatible service).
  That may incur cost/rate limits — out of scope for the ₹0 setup here.
- RAG in the cloud uses TF-IDF retrieval (the optional sentence-transformers/FAISS stack is too
  heavy for free tiers and is not in `requirements.txt`).

## 6. Free-tier limits & troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| App sleeps / “zzz” | Free tier idles apps out | Click wake-up; expect a cold start of ~1 min |
| Upload rejected / app crashes on big file | Memory cap (Streamlit Cloud ≈ 1 GB RAM) | Use smaller CSVs (≤ a few thousand rows is comfortable); the app caps uploads at 50 MB but RAM is the real limit |
| Dataset disappeared after refresh | Session state lives in memory; restarts reset it | Re-upload; history in SQLite does not persist across cloud restarts either |
| `ModuleNotFoundError` after deploy | Pin unavailable on host Python | Check logs; loosen/pin versions in `requirements.txt` |
| AI chat says offline | Expected in cloud (no Ollama) | Use locally with Ollama for narration |
| PDF has no chart images | kaleido not bundled (keeps the image small) | Charts are downloadable from the app as HTML; the PDF states this |
| Build takes long / timeouts | Heavy deps (xgboost etc.) | Trim `requirements.txt` (e.g. drop xgboost — code degrades gracefully) |

**Pre-publish checklist:** `.gitignore` correct · no `.venv`/`.db`/`.env` tracked · `app.py` at repo
root · `requirements.txt` at repo root · sample datasets committed · README links work.
