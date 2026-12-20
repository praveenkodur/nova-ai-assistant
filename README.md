# ✨ Nova AI Assistant

A production-style AI assistant built with **Streamlit** and **Groq**. Each user brings their own Groq API key.

| Feature | What it does |
|---|---|
| ✨ **Auto** | Reads your input and picks the right feature |
| 💬 **Ask** | Question & answer with conversation memory |
| 📝 **Summarize** | Bullets, paragraph, TL;DR or takeaways. Long documents are summarized in parts (map-reduce) |
| ✍️ **Create** | Writes a paragraph on any topic in the tone you choose |
| 🔎 **Fact-check** | Checks a claim against Wikipedia + live web search, and returns a verdict, confidence and cited sources marked *trusted* or *unverified* |

## Highlights

- **Structured, professional answers by default**: long-form answers with a bold summary, `##` headings,
  `###` sub-headings, bullet points, tables and a *Key takeaways* section (toggle *Structured output*).
- **Auto-charts**: any table with numbers in an answer is also drawn as an interactive chart. It picks line
  for years, quarters or months, bar for categories and donut for percentage shares, and you can switch the chart type or series.
- **Safe diagrams**: Mermaid diagrams are repaired (missing diagram type, unquoted labels) and drawn
  natively; if a diagram still can't be drawn, its source is shown instead of an error.
- **Error detector**: every failure (bad key, retired model, rate limit, daily quota, timeout, network, server
  error, context too long, malformed JSON, broken stream, empty answer, gibberish input…) becomes a clear
  message with a fix hint and, where useful, a **Retry** button. Details are in `core/errors.py`.
- **Resilience**: retries with exponential backoff and `retry-after`, automatic **model fallback**, a per-call
  timeout plus a total deadline per request, and parameters a model rejects are dropped and the request resent.
- **Session memory**: remembers your **name** ("my name is…", "call me…") and the conversation **for this
  session only**. Older turns are compressed into a short summary to save tokens. "Forget my name" works.
- **Response cache**: identical requests are answered instantly with 0 tokens (LRU + 1-hour TTL, per session,
  never shared between users).
- **Prompt quality**: local typo and vagueness detection; only flagged prompts go to a small model that fixes
  them, so clean prompts cost nothing extra. The app shows how it read your prompt.
- **Token optimisation**: `reasoning_effort="low"` for GPT-OSS, hidden reasoning, per-length token caps, a
  history token budget, a small helper model for side jobs, trimmed evidence, caching.
- **📈 Analytics view**: KPIs and charts for requests, tokens (per request + running total), latency
  (with average line), cache hit rate, requests and tokens per feature (summaries, fact-checks, paragraphs, Q&A), errors
  by type, and a downloadable request log.
- **Observability**: logs go to the console (Streamlit Cloud → *Manage app → Logs*) with API keys redacted. The
  Debug console shows logs, token stats, memory, retries and the exact prompts sent.

## Assignment solutions

Two short stand-alone scripts in `assignment/` map one-to-one to the assignment tasks:

| File | Question | Run |
|---|---|---|
| `q1_error_handling.py` | Chatbot that never crashes: empty-input check, try-except for wrong key / no internet / timeout / rate limit, friendly messages | `python assignment/q1_error_handling.py` |
| `q2_formatted_output.py` | Streamlit chat with headings, bullet points, numbered lists, answers in a bordered container, Clear Chat button | `streamlit run assignment/q2_formatted_output.py` |

The same features are built into the main app: empty input is stopped with a warning, every error is caught
and shown as a card, each answer sits in a bordered container, plain-text answers are reformatted with a
heading plus bullets or numbered steps, and a **Clear Chat** button sits above the chat box.

## Project layout

```
app.py              Streamlit UI
ui_style.py         CSS + HTML helpers (all text HTML-escaped)
ui_dashboard.py     Analytics view (Altair charts)
ui_render.py        draws answers: Markdown, Mermaid diagrams, auto-charts (Altair)
core/
  config.py         settings, models, limits, timeouts, trusted domains
  errors.py         error catalogue + classifier (Groq SDK, network, parsing)
  llm.py            Groq client: retries, fallback, deadlines, streaming, token accounting
  assistant.py      pipeline: input → name → route → fix → cache → feature → memory
  input_guard.py    empty / gibberish / too long / typos / vague prompt checks
  memory.py         session name + conversation memory with compression
  cache.py          LRU + TTL response cache
  factcheck.py      Wikipedia evidence, trusted-domain check, verdicts
  prompts.py        prompts for each feature + structured format + auto-routing
  analytics.py      per-request events + summaries for the dashboard
  rich.py           table detection -> chart data, Mermaid repair/validation
  logger.py         console + in-app logging with key redaction
assignment/         stand-alone solutions for the assignment questions
tests/              109 tests (unit + full UI tests with a mocked Groq API)
.streamlit/config.toml   theme
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest -q                     # optional: runs all tests, no API key needed
streamlit run app.py
```

Then paste your Groq key (free at https://console.groq.com/keys) in the sidebar and click **Connect**.

## Deploy to Streamlit Community Cloud

1. Push to GitHub:
   ```bash
   git init
   git add .
   git commit -m "Nova AI Assistant"
   git branch -M main
   git remote add origin https://github.com/<your-username>/nova-ai-assistant.git
   git push -u origin main
   ```
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Choose the repo, branch `main`, main file `app.py`. Under *Advanced settings* pick Python **3.11 or 3.12**.
4. Click **Deploy**. Every `git push` redeploys automatically.

No secrets are needed: users enter their own key, which stays in their browser session only.

## Notes

- Live web search for fact-checks uses Groq's built-in `browser_search` tool, which only works on
  `openai/gpt-oss-120b` / `openai/gpt-oss-20b`. With other models, fact-checks use Wikipedia only.
- Fact-checks are AI-assisted; open the cited sources for anything important.
