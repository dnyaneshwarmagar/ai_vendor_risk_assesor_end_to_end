# User guide — AI Vendor Risk Assessor

How a reviewer uses the product: what it includes, how to run it, and the end-to-end flow. For internals see [`code-flow.md`](code-flow.md) and [`m5-product.md`](m5-product.md).

## What this app is

**AI Vendor Risk Assessor** (Nimbu Mart) helps security and procurement answer questions like: *“Can support use Vendor X with customer tickets?”*

It researches the vendor, checks your policies and requirements, produces PASS/FAIL/UNKNOWN with evidence, drafts vendor questions, and **stops for a human decision**. The LLM never decides the final verdict.

### What it includes

| Piece | What you get |
|--------|----------------|
| **Streamlit UI** | Reviewer console: identity, question, assess, report, approve/reject |
| **FastAPI** | Queue assessments, poll jobs, approve, history, observability |
| **Worker** | Runs the LangGraph pipeline (Redis/RQ or inline) |
| **Policy RAG** | Answers from your policy docs (Qdrant + ACL by identity) |
| **Vendor research** | Live web search (Tavily) + extract + identity/injection checks |
| **Matcher** | Deterministic requirement checks (not LLM “approve”) |
| **Store** | Neon/Postgres (or SQLite) for assessment history |
| **Cloud stack** | Groq, Tavily, Qdrant Cloud, Neon, Upstash |

Outcomes you will see: **READY_FOR_APPROVAL**, **CONDITIONAL**, or **BLOCKED**.

## How to use it (as a reviewer)

### 1. Start the product

With `.env` filled for cloud keys (see [`.env.example`](../.env.example)):

```bash
uvicorn app.api:app --port 8000
python -m app.worker          # when VRA_INLINE_QUEUE=0
streamlit run app/ui.py
```

Or run API + worker + UI behind nginx (same shape as AWS EC2) against Neon/Upstash:

```bash
docker compose up --build
# open http://localhost/  — Streamlit via nginx; API is internal (http://api:8000)
```

GCP free-tier `e2-micro` + CI/CD: [`deploy-gcp.md`](deploy-gcp.md). Optional AWS: [`deploy-aws-ec2.md`](deploy-aws-ec2.md).

Local UI without Docker: `streamlit run app/ui.py` with `VRA_API_BASE=http://127.0.0.1:8000`.

### 2. Sidebar inputs

- Pick **Signed-in user** (`reviewer`, `alice`, `bob`, …) — ACL groups come from the server, not free text
- Set **tier** (T1/T2/T3), **users**, **vendor**, **official domain**
- Enter the **question**

### 3. Assess

Click **Assess (queued)**. The UI posts to `POST /assess` and polls `GET /jobs/{id}` until the job is `awaiting_approval`, `completed`, or `failed`.

### 4. Read the result

- Overall status and reason
- Requirement table (verdict, severity, reason, evidence URLs)
- Open questions for the vendor (downloadable)
- Trace tree and stage timings
- Prior runs for that vendor

### 5. Human gate

When status is `awaiting_approval`:

- **Reject** is always available
- **Approve** is offered only if overall is not **BLOCKED**
- Add reviewer name and comment — the decision is stored and survives restart

### 6. Observability (optional)

Use **Refresh observability** / show the last-20 table for:

- **p50 / p95 duration** and **cost** over recent runs
- A table of those runs (run id, vendor, overall, status, cost, duration)
- Per-stage timings (p50/p95 ms) when available

This is an ops view of recent work — not a full “all vendors ever” inventory.

## How many vendors have been assessed?

There is **no dedicated “total vendors assessed” counter** in the UI. Use one of these:

### In the UI

- **Observability** → last **20 runs** only. Count unique names in the `vendor` column (the same vendor assessed twice counts as two runs).
- **Vendor history** (right side after an assess) → history for the **one** vendor name you typed, not a global list.

### Via API

```text
GET http://127.0.0.1:8000/observability?limit=20
```

Recent runs only (same backing query as the UI table).

```text
GET http://127.0.0.1:8000/vendors/Notion/history
```

Runs for that vendor; response `n` is how many history rows were returned (capped by `limit`).

### Exact all-time count (Postgres / Neon)

Distinct vendors:

```sql
SELECT COUNT(DISTINCT lower(vendor)) AS vendors_assessed
FROM assessments;
```

Total assessment runs:

```sql
SELECT COUNT(*) AS assessment_runs FROM assessments;
```

Only finished / waiting-for-human runs:

```sql
SELECT COUNT(DISTINCT lower(vendor))
FROM assessments
WHERE status IN ('completed', 'awaiting_approval');
```

**Summary:** UI ≈ recent sample; for a true “how many vendors” number, query Neon’s `assessments` table (`COUNT(DISTINCT lower(vendor))`).

## User flow (end to end)

```mermaid
flowchart TD
  user[Reviewer opens UI] --> identity[Pick identity vendor and question]
  identity --> assess[Click Assess]
  assess --> queue[API enqueues job]
  queue --> worker[Worker runs pipeline]
  worker --> route{Router}
  route -->|policy| policyQa[Policy Q and A]
  route -->|vendor facts| researchOnly[Vendor research]
  route -->|can we use this| full[Research match and questions]
  full --> gate[Pause awaiting_approval]
  gate --> uiRead[Reviewer reads report]
  uiRead --> decide{Approve or Reject}
  decide --> done[Decision recorded and history]
```

In plain words: ask → system researches and scores → you get a review packet → **you** approve or reject → it is logged for that vendor.

## Other ways to use it (not the UI)

| Path | How |
|------|-----|
| **CLI one-shot** | `python run_assessor.py` (demo / offline path) |
| **API only** | `POST /assess` → poll `GET /jobs/{id}` → `POST /approve/{id}` |
| **Policy-only ask** | `POST /ask` when the question does not need a full assessment |

## Related docs

| Doc | Focus |
|-----|--------|
| [`m5-product.md`](m5-product.md) | Product architecture, Neon/Upstash, ACL |
| [`deploy-aws-ec2.md`](deploy-aws-ec2.md) | Free-tier EC2 deploy (one image, nginx) |
| [`code-flow.md`](code-flow.md) | Pipeline stages and code entry points |
| [`m6-evaluation.md`](m6-evaluation.md) | Scorecards, live eval, demo checklist |
| [`../reports/live_eval_report.md`](../reports/live_eval_report.md) | Latest live quality bar |
