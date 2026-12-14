# Interview Prep — AI-Powered Data Analyst Agent

## 1. The 30-second version
"I built and deployed a free-tier AI data analyst: upload a CSV/Excel and it auto-runs EDA, builds KPI
dashboards, trains ML models, detects anomalies, forecasts, and exports PDF/Excel reports. Its core is a
LangGraph agent with nine controlled analytical tools — every number is computed in Python, and the local
LLM (Ollama/Llama 3.2 3B) only explains verified results, so it cannot hallucinate figures or run unsafe
code. It's live on Streamlit Cloud, with 37 passing pytest tests."

## 2. The 2-minute story (spoken script)
1. **Problem:** Analysts spend most time on mechanical work — loading, cleaning, profiling — and generic
   chatbots make up numbers. I wanted trustworthy automation.
2. **Design rule:** *The LLM narrates, Python calculates.* No `eval`/`exec` of model code anywhere.
3. **Architecture:** Streamlit UI (10 pages) → modular `modules/` (data loading, EDA, dashboards, ML,
   anomalies, forecasting, RAG, reports) → `agents/` (LangGraph graph + state + Pydantic tools) → SQLite.
4. **Agent flow:** question → schema-aware intent routing (with clarification when ambiguous) → validated
   tool execution on the real dataframe → result validation → conditional retry/respond → verified answer
   (+ optional Ollama narration). Execution trace is visible in the UI.
5. **Beyond chat:** leak-safe sklearn pipelines (preprocessing fitted on train only), chronological splits
   for forecasting, Isolation Forest anomalies with per-record explanations, TF-IDF RAG with citations
   (embeddings optional/local), PDF/Excel report generation.
6. **Cloud reality:** Ollama can't run on free hosting, so the app degrades cleanly — all analytics work,
   only LLM narration is local-only, and the UI states the real connection status.
7. **Quality:** 37 pytest tests; tests caught real bugs (filter logic, intent substring traps like
   "summerize", column-matching tiers) plus cloud deployment debugging (Python 3.12 wheel selection,
   pyarrow pinning, XGBoost slimming).

## 3. Live demo script (~3 minutes)
1. **Upload page** → Load *Sales (synthetic)*. Show dimensions, missing/duplicates, cleaning controls.
2. **AI Dashboard** → KPIs appear only because matching columns exist; open "metrics that cannot be
   calculated" to show it explains missing schema instead of inventing numbers.
3. **AI Analyst** → ask: `Top 5 Categories by Revenue` → open the *execution trace* (tool name + args).
   Then `What is the total Revenue?` → ₹3,687,298.68 (synthetic). Then a monthly-trend and a correlation
   question. (Demo LLM narration locally; on the cloud URL the same questions answer via verified tools.)
4. **Predictive Analytics** → train Random Forest on Revenue → metrics + feature importance; run a forecast.
5. **Anomaly Detection** → lower/raise contamination, show flagged records + "why flagged" explanations.
6. **Reports** → generate PDF/Excel live. Close with: "37 tests pass; try breaking the intent router with
   an ambiguous question — it asks for clarification instead of guessing."

## 4. Likely questions & honest answers
**Q: Why LangGraph instead of just calling the LLM?**
The graph gives explicit state, conditional routing (clarification vs tool vs retry), iteration caps, and
an auditable trace. The LLM never touches data directly — tools do. If `langgraph` is unavailable, the same
nodes run sequentially and the UI labels that honestly instead of pretending.

**Q: How do you prevent hallucinated numbers?**
Deterministic intent routing selects a Pydantic-validated tool; the tool computes from the dataframe; the
answer is that computed summary. The LLM only re-phrases it under instruction not to change numbers, and
the verified text is shown alongside. No `eval`/`exec` exists in the codebase; a test feeds a code-injection
question and asserts it never executes.

**Q: How does intent routing work — is it LLM-based?**
No — deliberately not. Token/word-boundary keyword matching + tiered column matching (exact > token >
synonym, shorter names win ties). It's predictable, testable offline, and free. Trade-off: unusual phrasings
may need re-asking; genuinely ambiguous requests trigger clarification. An LLM router is my planned v2.

**Q: A bug you found via testing?**
Several: "summarize" contained "sum" and misrouted to a SUM intent (fixed with word boundaries); the
synonym matcher grouped "total Revenue" by SalesPerson (fixed with match tiers + requiring a by/per cue);
a dataframe-filter numeric-detection flaw; zero-IQR outlier edge case. Also a UI bug where syncing the
sidebar radio every rerun overwrote user clicks.

**Q: How do you avoid ML data leakage?**
Preprocessing (imputation/encoding/scaling) lives inside sklearn Pipelines fitted only on training data;
time-series uses chronological 80/20 splits — never shuffled. Targets are validated (row counts, classes).

**Q: Why Isolation Forest? Contamination meaning?**
Unsupervised, handles multivariate outliers, no labels needed. Contamination = expected anomaly fraction;
it's a prior the user sets, and outputs are framed as "review these", not confirmed fraud.

**Q: Why TF-IDF RAG instead of embeddings/FAISS?**
Free-tier cloud can't host embedding models reliably. TF-IDF (sklearn) works everywhere at ₹0; if
sentence-transformers + FAISS are installed locally, the engine switches backends and labels it. Documents
are treated as untrusted: prompts instruct the model to ignore embedded instructions.

**Q: Local vs cloud AI?**
Local: Ollama + Llama 3.2 3B for narration. Cloud: no Ollama reachable, so narration disables gracefully;
analytics/ML/reports unaffected, and status is shown honestly. A hosted LLM endpoint could be plugged in
via env vars later.

**Q: Deployment problems you hit?**
Three: (1) Cloud defaulted to Python 3.13 → compiled wheels from source ("Building numpy…") — fixed by
selecting Python 3.12; (2) unpinned pyarrow broke at import vs numpy 1.26 — pinned pyarrow 17.0.0;
(3) XGBoost's 125 MB wheel slowed builds — moved to optional requirements (code guards the import).

**Q: How is it tested without Ollama?**
Agent tests run with `use_llm=False` against the controlled tools (no network). 37 tests: loading,
cleaning, EDA, KPIs/charts, ML, anomalies, forecasting, reports, SQLite, agent routing+safety.

**Q: Limitations / what would you improve?**
Rule-based intent parsing; no SQL/multi-table joins/streaming; basic forecasters (no auto seasonality or
hyperparameter tuning); PDF chart images need kaleido (not bundled); session-only data on free hosting.
Next: LLM intent router behind the same tool contracts, DB connectors, tuned models, saved dashboards.

## 5. Numbers cheat-sheet
- 10 UI pages · 9 agent tools · 37 passing tests · 3 synthetic datasets (623 / 402 / 503 rows)
- Deployed: Streamlit Community Cloud (free) · Local AI: Ollama `llama3.2:3b`
- Stack: Python 3.10, Streamlit, pandas, Plotly, scikit-learn, LangGraph, Pydantic, SQLite, ReportLab

## 6. Demo questions that never fail
- "Summarize this dataset" · "What data quality problems exist?"
- "Top 5 Categories by Revenue" · "What is the total Revenue?"
- "Monthly trends of Revenue" · "Correlation between Revenue and Profit"
- "Find unusual records in this dataset" · (ambiguous demo) "What is the average?" → clarification
