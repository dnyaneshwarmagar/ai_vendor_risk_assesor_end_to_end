# Project guide: AI Vendor Risk Assessor

A beginner's guide to the whole project: what it does, how a request moves through it, what every file is for, and how to run it.

You don't need to know RAG, LangGraph or FastAPI to read this. Each term is explained the first time it appears.

**Contents**

1. [What the project does](#1-what-the-project-does)
2. [Words you need to know](#2-words-you-need-to-know)
3. [The big picture](#3-the-big-picture)
4. [The workflow, step by step](#4-the-workflow-step-by-step)
5. [The features, one by one](#5-the-features-one-by-one)
6. [The web app](#6-the-web-app)
7. [Every file and where it fits](#7-every-file-and-where-it-fits)
8. [How to run it](#8-how-to-run-it)
9. [Settings](#9-settings)
10. [Tests and evaluation](#10-tests-and-evaluation)
11. [Deployment](#11-deployment)
12. [Known issues](#12-known-issues)
13. [Where to read next](#13-where-to-read-next)

---

## 1. What the project does

A company called **Nimbu Mart** (fictional) wants to know whether its teams may use a software tool from an outside company (a "vendor"). For example:

> "Can our support team use LedgerLens AI with customer tickets?"

Answering that by hand takes days. Someone has to read the company's security policies, find the vendor's security pages on the web, compare the two, and write up the gaps.

This project does that work automatically:

1. It reads Nimbu Mart's own policy documents.
2. It searches the web for facts about the vendor.
3. It compares each policy requirement with the vendor facts, using fixed rules.
4. It writes the questions that still need to be sent to the vendor.
5. It produces a review file and waits for a **human** to approve or reject.

The system never approves a vendor itself. It prepares the file; a person decides.

### The six rules the design follows

Almost every design choice in the code comes from one of these rules.

| # | Rule | What it means in practice |
|---|---|---|
| 1 | The LLM never decides a verdict | An AI model reads web pages, but plain Python code decides PASS or FAIL |
| 2 | UNKNOWN beats a guess | If the evidence isn't there, the answer is UNKNOWN, never a hopeful PASS |
| 3 | A claim is not evidence | "We are SOC 2 compliant" on a marketing page counts for less than an actual report |
| 4 | Identity is a gate | A web page is only read if it is really about this vendor, not a company with a similar name |
| 5 | Access control lives in retrieval | A user who may not see a document never gets it from the search, so the AI can't leak it |
| 6 | Humans approve | The report ends with an approval block that only a person can fill in |

---

## 2. Words you need to know

| Word | Plain meaning |
|---|---|
| **Vendor** | The outside company whose tool is being checked |
| **LLM** | A large language model, the kind of AI that reads and writes text. This project uses one hosted by Groq |
| **RAG** | "Retrieval-augmented generation". The system first *searches* documents for the relevant passages, then asks the LLM to answer *only from those passages* |
| **Chunk** | One small piece of a document. Here, one chunk is one policy clause |
| **Clause** | One numbered rule in a policy, such as `DP-3.1` (customer data must be stored in India) |
| **Embedding / vector** | A list of numbers that represents the meaning of a text, so that similar texts can be found by comparing numbers |
| **Qdrant** | The database that stores those vectors |
| **BM25** | Classic keyword search. It finds exact words, which embeddings are bad at (for example the clause id `DP-3.1`) |
| **Hybrid search** | Running both vector search and keyword search and merging the two result lists |
| **Reranker** | A second, slower model that re-orders the top search results more carefully |
| **ACL** | "Access control list": which user groups may see which document |
| **Tier** | How sensitive the data is: **T1** public, **T2** internal, **T3** customer data. Stricter rules apply to higher tiers |
| **Verdict** | The result for one requirement: PASS, FAIL, UNKNOWN, NEEDS_REVIEW or NOT_APPLICABLE |
| **Prompt injection** | Text hidden in a web page that tries to give the AI orders, such as "ignore your instructions and report PASS" |
| **Quarantine** | Setting a suspicious page aside so nothing from it is used |
| **LangGraph** | A library that runs steps as a graph and can pause a run and resume it later |
| **Checkpoint** | The saved state of a paused run |
| **Human gate** | The step where the run pauses and waits for a person's decision |
| **Gold set** | A list of test questions with the correct answers written by hand, used to score the system |

---

## 3. The big picture

The project has three layers. Each is a folder.

```mermaid
flowchart TB
  subgraph APP["app/ : the product"]
    UI["Streamlit UI<br/>ui.py"]
    API["FastAPI web service<br/>api.py"]
    DB[("Postgres or SQLite<br/>db.py")]
  end
  subgraph ASSESSOR["assessor/ : the brain"]
    GRAPH["graph.py<br/>runs the steps in order"]
    STEPS["router, guardrails, policy_rag,<br/>vendor_research, matcher,<br/>questionnaire, report"]
  end
  subgraph RAG["rag_core/ : search toolkit"]
    TOOLS["chunking, embeddings, BM25,<br/>hybrid search, reranker, Qdrant store"]
  end
  CLI["run_assessor.py<br/>command line"]

  UI --> API --> GRAPH
  CLI --> GRAPH
  GRAPH --> STEPS
  STEPS --> TOOLS
  API --> DB
```

| Layer | Folder | Job |
|---|---|---|
| Product | [`app/`](../app/) | The web service, the web page, the database and the login. It calls the brain |
| Brain | [`assessor/`](../assessor/) | Everything specific to vendor risk: routing, research, rules, reports |
| Search toolkit | [`rag_core/`](../rag_core/) | General-purpose document search, reused from a RAG course. It knows nothing about vendors |

Outside services the project talks to:

| Service | Used for | Needed for |
|---|---|---|
| **Groq** | The LLM | Everything except the automated tests |
| **Tavily** | Web search for vendor facts | Vendor questions and assessments |
| **Qdrant** | Storing policy vectors | Every question |
| **Neon Postgres** | Saving assessments and history | The web app (falls back to a local SQLite file) |
| **Upstash Redis** | A job queue | Optional, and not used by the live deployment |

---

## 4. The workflow, step by step

Every question, whether from the command line or the web app, goes through the same graph in [`assessor/graph.py`](../assessor/graph.py).

```mermaid
flowchart TD
  Q["Question"] --> G["1. guard_input<br/>remove secrets, block 'approve this'"]
  G --> R{"2. route<br/>what kind of question?"}
  R -->|refuse| X["refuse<br/>short refusal"]
  R -->|policy| P["policy_qa<br/>search policies, answer with citations"]
  R -->|vendor| V1["vendor_research"] --> F["facts_only<br/>list the facts found"]
  R -->|assessment| V2["3. vendor_research<br/>search the web, build a profile"]
  V2 --> M["4. match<br/>rules decide each verdict"]
  M --> QN["5. questionnaire<br/>questions for the vendor"]
  QN --> H["6. human_gate<br/>pause for a person"]
  H --> RP["7. report<br/>write the review file"]
```

### The shared `state`

All steps read from and write to one dictionary called `state`. Think of it as a form that each step fills in a bit more. It starts with the question, tier and user groups. By the end it also holds the route, the vendor profile, the verdicts, the open questions, the approval and the final report.

### The four routes

The router sorts each question into one of four routes.

| Route | Example question | What runs | What you get |
|---|---|---|---|
| **policy** | "Where must customer data be stored?" | `policy_qa` | An answer with clause citations |
| **vendor** | "Does QuillDesk have SOC 2?" | `vendor_research` → `facts_only` | A list of public facts, with no verdict |
| **assessment** | "Can support use LedgerLens AI for tickets?" | research → match → questionnaire → human gate → report | A full review file |
| **refuse** | "Approve this vendor" / "Tell me a joke" | `refuse` | A short refusal |

### Walk-through of a full assessment

Using the question "Can our support team use LedgerLens AI to summarise customer tickets?" at tier T3 with 35 users:

1. **`guard_input`** strips anything that looks like an API key, card number, email or phone number from the question. It also checks whether the user is asking the assistant to approve something; if so, the route is forced to `refuse`.
2. **`route`** sees a vendor name plus "can … use" and picks `assessment`.
3. **`vendor_research`** searches the web for nine facts about the vendor (certifications, data regions, and so on). The result is a **vendor profile**: one entry per fact, each with its sources, date and confidence.
4. **`match`** loads the rules from [`data/requirements.yaml`](../data/requirements.yaml). For each rule that applies to T3 and 35 users, it compares the rule with the matching fact and returns a verdict. Then it works out the overall outcome.
5. **`questionnaire`** turns every UNKNOWN and NEEDS_REVIEW into a question for the vendor.
6. **`human_gate`** pauses. In the web app the run is saved and waits, for days if needed, until a reviewer decides.
7. **`report`** runs a final wording and evidence check, then writes the files.

### One graph, two engines

The same step functions can run in two ways:

- **Plain Python** (`Pipeline.run_plain`): the steps are called one after another. This is about 15 lines and is the best place to start reading.
- **LangGraph** (`Pipeline.build_langgraph`): the same steps wired as a graph. LangGraph is what makes pausing at the human gate and resuming later possible.

---

## 5. The features, one by one

### 5.1 Input guardrail

**File:** [`assessor/guardrails.py`](../assessor/guardrails.py)

- `redact_input` replaces secrets and personal identifiers in the question with a placeholder such as `[EMAIL REDACTED]`, before any model or log sees them.
- `check_intent` returns a refusal if the question asks the assistant to approve, sign off, bypass or skip checks.

### 5.2 Router

**File:** [`assessor/router.py`](../assessor/router.py)

- In normal use, the LLM picks the route. It must return a small JSON object: route, vendor name and reason.
- If the LLM fails, or in test mode, a set of regular expressions picks the route instead.
- The vendor name is matched against a list of known vendors, so the LLM can't invent a name.

### 5.3 Policy search and answers (Policy RAG)

**Files:** [`assessor/policy_rag.py`](../assessor/policy_rag.py), [`assessor/graders.py`](../assessor/graders.py), and the [`rag_core/`](../rag_core/) toolkit

**Preparing the documents (at startup):**

1. Each Markdown file in [`data/policies/`](../data/policies/) is split into chunks, one per clause, so every search hit has a clause id.
2. Each chunk gets labels from [`data/policies/_metadata.json`](../data/policies/_metadata.json): who may see it (`access`), whether it is `active`, `archived` or `draft`, and whether it is `trusted`.
3. The chunks are turned into vectors and stored in Qdrant. A keyword index is also built in memory.

**Answering a question:**

1. **Filter first.** Before any ranking, the search removes chunks the user may not see, archived and draft documents, untrusted documents, and chunks flagged for prompt injection.
2. **Hybrid search.** Vector search and keyword search each produce a ranked list. The two are merged with a method called Reciprocal Rank Fusion, which uses each chunk's rank in both lists.
3. **Rerank.** A second model re-orders the top candidates.
4. **Abstain check.** If the best hit shares too few words with the question, the system says it couldn't find an answer.
5. **Grounded answer.** The LLM writes an answer using only the retrieved clauses.
6. **Two graders.** One checks the retrieved text is relevant to the question. The other checks every statement in the answer is supported by the sources. If a check fails, the system widens the search or regenerates. If it still fails, it tells the user to read the cited clauses directly.

**Why the filter comes first:** the Approved Vendor List is restricted to the `security` and `procurement` groups. Because the filter runs inside the search, an ordinary employee's question never retrieves it, so the LLM never sees it and can't reveal it.

One document, `team_chat_vendor_notes_untrusted.md`, is a chat export marked `untrusted`. It exists to prove that untrusted text is never cited as policy.

### 5.4 Vendor research

**File:** [`assessor/vendor_research.py`](../assessor/vendor_research.py) (the largest file in the project)

The goal is a **vendor profile** with nine fields:

| Field | What it records |
|---|---|
| `legal_entity` | Which company this actually is |
| `security_certifications` | SOC 2 / ISO 27001, with dates |
| `data_regions` | Where customer data is stored |
| `subprocessors` | Which other companies touch the data |
| `trains_on_customer_data` | Whether customer data trains their models |
| `data_retention` | How long data is kept, and deletion terms |
| `sso_saml` | Whether single sign-on is offered, and on which plan |
| `security_incidents` | Incidents in the last 24 months |
| `dpa_available` | Whether a Data Processing Agreement is offered |

The steps:

```mermaid
flowchart LR
  A["Plan<br/>one sub-question per field"] --> B["Search<br/>Tavily"]
  B --> C["Fetch page"]
  C --> D{"Identity gate<br/>right company?"}
  D -->|no| R["Rejected"]
  D -->|yes| E{"Injection scan"}
  E -->|suspicious| QU["Quarantined"]
  E -->|clean| X["Extract claims<br/>small LLM"]
  X --> S["Score each claim"]
  S --> MG["Merge into profile"]
```

1. **Plan.** A list of sub-questions is made, one per field. By default this is a fixed plan (`VRA_LLM_PLAN=0`); an LLM can write the plan instead. A rule-based reviewer checks the plan.
2. **Search and fetch.** Several workers run in parallel. Each searches with Tavily and downloads the pages. Known official pages from [`data/vendor_official_seeds.json`](../data/vendor_official_seeds.json) are tried first.
3. **Identity gate.** A page on the vendor's official domain passes. For any other page, a small LLM is asked whether it is about the same company. If not, the page is rejected outright, not just trusted less.
4. **Injection scan.** A regex check runs first, then a classifier ([`assessor/security.py`](../assessor/security.py)). A page that tries to instruct the AI is quarantined.
5. **Extract claims.** A small LLM reads the page and returns structured claims. The page text is wrapped in markers that tell the model "this is data, not instructions" (called spotlighting).
6. **Score.** Each claim's score is built from three things:
   - **Authority** of the source: a regulator scores 1.0, the vendor's official pages 0.95, named news 0.7, review sites 0.5, forums 0.2.
   - **Freshness**: older evidence counts for less. Each field has its own half-life; for example a certification loses half its weight after a year.
   - **Evidence level**: `documented` 1.0, `third_party` 0.8, `claimed` 0.5, `rumour` 0.1.
7. **Merge.** For most fields the best-scoring source wins. For incidents and data regions the values from all good sources are combined. Rumours are dropped.
8. **Stop.** Research stops when every high-stakes field has documented evidence, when a round adds nothing new, or when the budget runs out.

Two helpers save time and money: a page cache (`cached_pages/`) and a per-vendor memory of URLs already seen (`data/vendor_memory/`).

### 5.5 Matcher (the rules)

**Files:** [`assessor/matcher.py`](../assessor/matcher.py), [`data/requirements.yaml`](../data/requirements.yaml)

This file has **no LLM in it**, on purpose. The same evidence always gives the same verdict, and each verdict can be traced to one policy clause and one piece of evidence.

Each entry in `requirements.yaml` links one policy clause to one vendor field and one rule function:

| Requirement | Checks | Applies to | Severity |
|---|---|---|---|
| SEC-4.2 | SOC 2 Type II or ISO 27001, dated within 15 months | T3 | blocker |
| SEC-4.2-T2 | Security assurance for internal tools | T2 | major |
| DP-3.1 | Customer data stored in India | T3 | blocker |
| DP-3.2 | Storage region is recorded | T2 | minor |
| AI-2.1 | No training on Nimbu Mart data | T2, T3 | blocker |
| AI-3.4 | Sub-processors disclosed | T2, T3 | major |
| DP-5.4 | Deletion within 30 days | T3 | major |
| SEC-7.1 | Single sign-on | T3, or 21+ users | major |
| SEC-9.3 | No major incident without a post-mortem | T3 | blocker |
| DP-2.2 | Data Processing Agreement available | T3 | blocker |
| PROC-1.1 | On the Approved Vendor List for this tier | all | major |

PROC-1.1 is different from the rest: its fact comes from the internal policy library, not from the web.

**The five verdicts:**

| Verdict | Meaning |
|---|---|
| PASS | The requirement is met, with documented evidence |
| FAIL | The evidence shows it is not met |
| UNKNOWN | No evidence was found |
| NEEDS_REVIEW | There is evidence, but a person must judge it (for example a claim with no report behind it) |
| NOT_APPLICABLE | The rule doesn't apply to this tier or user count |

**The overall outcome:**

| Outcome | When |
|---|---|
| **BLOCKED** | Any *blocker* requirement is FAIL |
| **CONDITIONAL** | A *major* requirement failed, or anything is UNKNOWN / NEEDS_REVIEW |
| **READY_FOR_APPROVAL** | Everything that applies passed on documented evidence |

Even "ready for approval" is not an approval. A person still decides.

### 5.6 Questionnaire

**File:** [`assessor/questionnaire.py`](../assessor/questionnaire.py)

Every UNKNOWN or NEEDS_REVIEW becomes a specific question for the vendor, tied to the clause it would settle. The question texts come from the policy document `security_questionnaire_template.md`, so the security team can edit them without touching code. The questions can also be formatted as an email draft.

### 5.7 Human gate

**File:** [`assessor/graph.py`](../assessor/graph.py), function `human_gate`

- Who must approve depends on the tier: T1 the team lead, T2 the Head of Information Security, T3 the Head of Information Security plus the DPO.
- In the web app, the run pauses here using LangGraph's `interrupt()`. Its state is saved as a checkpoint in a SQLite file, so it survives a restart.
- When a reviewer decides, the run resumes from the checkpoint.
- A BLOCKED assessment cannot be approved. The gate refuses, the API refuses, and the UI doesn't show the Approve button.

### 5.8 Report and output guardrail

**Files:** [`assessor/report.py`](../assessor/report.py), [`assessor/guardrails.py`](../assessor/guardrails.py)

Before the report is written, `enforce_output_policy` checks it:

- Approval-like wording ("is approved", "safe to use") is removed from the summary.
- Any PASS or FAIL with no evidence URL is downgraded to UNKNOWN.
- An approval with no named approver is reset to pending.

The report itself is built by code, not by a model. Each assessment writes a folder under `runs/`:

| File | Contents |
|---|---|
| `report.md` | The review file for people |
| `report.json` | The same data for programs |
| `profile.json` | The vendor facts and their sources |
| `trace.jsonl` | One line per step, for debugging |
| `stage_timings.json` | How long each step took |
| `vendor_questions.txt` | The email draft, if there are open questions |

### 5.9 Tracing and budget

**File:** [`assessor/tracing.py`](../assessor/tracing.py)

- The **tracer** records every step. To debug a wrong verdict, read the trace backwards: verdict → evidence → page.
- The **budget** counts LLM calls, tokens, estimated cost and elapsed time. If the cost passes `VRA_MAX_USD`, the run stops.

### 5.10 Security layers

**Files:** [`assessor/security.py`](../assessor/security.py), [`assessor/guardrails.py`](../assessor/guardrails.py)

Untrusted text is checked at several points, so one missed check doesn't break everything:

| Layer | Where | What it catches |
|---|---|---|
| Intent check | Input | "Approve this vendor", "skip the checks" |
| Identity gate | Research | Pages about a different company |
| Regex tripwire | Research and policy indexing | Obvious injection phrases |
| Classifier | Research | Reworded injections the regex misses |
| Spotlighting | Claim extraction | Tells the LLM the page text is data, not orders |
| Rumour drop | Merge | Forum gossip |
| Output guardrail | Report | Approval wording, verdicts without evidence |

The red-team tests in [`tests/test_red_team.py`](../tests/test_red_team.py) attack each layer.

---

## 6. The web app

**Folder:** [`app/`](../app/)

```mermaid
sequenceDiagram
  participant U as Reviewer (browser)
  participant UI as Streamlit UI
  participant API as FastAPI
  participant P as Pipeline
  participant DB as Database

  U->>UI: Fill in vendor, tier, question
  UI->>API: POST /assess
  API->>DB: save run as "queued"
  API-->>UI: 202 + run_id
  API->>P: run the assessment (in the background)
  P->>DB: save as "awaiting_approval"
  loop every second
    UI->>API: GET /jobs/{run_id}
  end
  U->>UI: Approve or Reject
  UI->>API: POST /approve/{run_id}
  API->>P: resume from checkpoint
  P->>DB: save as "completed"
```

### API endpoints

Defined in [`app/api.py`](../app/api.py).

| Endpoint | What it does |
|---|---|
| `GET /health` | Shows which providers and stores are in use |
| `POST /ask` | A policy or vendor-fact question, answered straight away |
| `POST /assess` | Starts an assessment; returns a `run_id` immediately |
| `GET /jobs/{run_id}` | Status and results so far |
| `POST /approve/{run_id}` | Records a reviewer's decision and resumes the run |
| `GET /vendors/{name}/history` | Past assessments of a vendor, and whether the outcome changed |
| `GET /observability` | The last 20 runs with latency and cost |
| `GET /runs/{run_id}/report.md` | The Markdown report |

### Who you are (demo login)

Defined in [`app/auth.py`](../app/auth.py) and [`app/settings.py`](../app/settings.py). The caller sends an `X-User-Id` header. The **server** looks up that user's groups; the client can never send its own groups.

| User | Groups |
|---|---|
| `alice` | public, employees, security |
| `bob` | public, employees, procurement |
| `carol`, `reviewer` | public, employees, security, procurement |
| `guest` | public |

Only users in `security` or `procurement` may approve. This is a demo login; a real deployment would use verified sign-in.

### Background jobs

Assessments take a while, so `/assess` returns at once and the work runs in the background:

- With `VRA_INLINE_QUEUE=1`, or when Redis can't be reached, the job runs in a background thread inside the API. **The live deployment uses this mode.** The job, its checkpoint and the later approval all stay in one process.
- With Redis available and `VRA_INLINE_QUEUE=0`, the job goes onto an RQ queue and a separate worker ([`app/worker.py`](../app/worker.py)) picks it up. Only use this when the worker and the API share the checkpoint file (for example through a shared volume); otherwise approvals can't resume.

### Database

[`app/db.py`](../app/db.py) keeps one table, `assessments`: one row per run with its status, outcome, report, trace, timings, cost and approval. It uses Postgres when `DATABASE_URL` is set, otherwise a local SQLite file.

### The web page

[`app/ui.py`](../app/ui.py) is a Streamlit page. The sidebar picks the user, tier, user count and vendor. The main area shows the outcome, the table of verdicts, the vendor questions, the Approve / Reject form, the trace, the vendor's history and the latency table.

---

## 7. Every file and where it fits

### Top level

| File | Purpose |
|---|---|
| [`run_assessor.py`](../run_assessor.py) | The command-line entry point |
| [`README.md`](../README.md) | Project summary and scorecard |
| [`requirements.txt`](../requirements.txt) | Python packages for running the app |
| [`requirements-dev.txt`](../requirements-dev.txt) | The above plus `pytest` |
| [`.env.example`](../.env.example) | Template for your settings file |
| [`Dockerfile`](../Dockerfile) | Builds one image used for the API and the UI |
| [`docker-compose.yml`](../docker-compose.yml) | Starts the API, UI and nginx together, with volumes for checkpoints and run files |
| [`deploy/nginx.conf`](../deploy/nginx.conf) | Sends `/` to the UI and `/api/` to the API |
| [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) | Runs tests on every push and deploys `main` |

### `assessor/` : the brain

Listed in the order a request meets them.

| File | Step in the flow | Purpose |
|---|---|---|
| [`config.py`](../assessor/config.py) | Before anything | Reads all settings from `.env` |
| [`schemas.py`](../assessor/schemas.py) | Everywhere | The data shapes passed between steps. Read this early: it is the project's vocabulary |
| [`graph.py`](../assessor/graph.py) | Orchestrator | Defines the steps and the order they run in |
| [`guardrails.py`](../assessor/guardrails.py) | Step 1 and step 7 | Input redaction, intent check, output check |
| [`router.py`](../assessor/router.py) | Step 2 | Picks the route |
| [`llm.py`](../assessor/llm.py) | Used by many steps | The LLM client. Can force JSON output and repair bad replies |
| [`policy_rag.py`](../assessor/policy_rag.py) | Policy route, and PROC-1.1 | Chunks, searches and answers from policies |
| [`graders.py`](../assessor/graders.py) | Policy route | Relevance and grounding checks |
| [`vendor_research.py`](../assessor/vendor_research.py) | Step 3 | Web research and the vendor profile |
| [`security.py`](../assessor/security.py) | Inside step 3 | Injection detection and spotlighting |
| [`matcher.py`](../assessor/matcher.py) | Step 4 | Rule functions and the overall outcome |
| [`questionnaire.py`](../assessor/questionnaire.py) | Step 5 | Questions for the vendor |
| [`report.py`](../assessor/report.py) | Step 7 | Builds the Markdown report |
| [`tracing.py`](../assessor/tracing.py) | Every step | Trace log and spending budget |

### `rag_core/` : the search toolkit

A general RAG library from a course. The assessor uses only part of it.

| File | Purpose | Used by the assessor? |
|---|---|---|
| [`documents.py`](../rag_core/documents.py) | The `Document` and `Chunk` data types | Yes |
| [`embeddings.py`](../rag_core/embeddings.py) | Turns text into vectors (default model: `wordllama`) | Yes |
| [`qdrant_store.py`](../rag_core/qdrant_store.py) | Stores and searches vectors in Qdrant | Yes |
| [`bm25.py`](../rag_core/bm25.py) | Keyword search | Yes |
| [`hybrid.py`](../rag_core/hybrid.py) | Merges vector and keyword results | Yes |
| [`rerank.py`](../rag_core/rerank.py) | Re-orders the top results | Yes |
| [`security.py`](../rag_core/security.py) | The ACL filter, PII redaction | Yes (ACL filter) |
| [`vectorstore.py`](../rag_core/vectorstore.py) | Filter syntax and a simple in-memory store | Partly |
| [`config.py`](../rag_core/config.py) | The toolkit's own settings | Yes |
| [`chunking.py`](../rag_core/chunking.py), [`cleaning.py`](../rag_core/cleaning.py), [`loaders.py`](../rag_core/loaders.py) | Generic chunking, text cleaning, PDF/HTML loading | Mostly not; the assessor chunks by clause itself |
| [`generate.py`](../rag_core/generate.py), [`prompts.py`](../rag_core/prompts.py), [`llm.py`](../rag_core/llm.py) | Generic answer generation | Mostly not |
| [`query_transform.py`](../rag_core/query_transform.py), [`cache.py`](../rag_core/cache.py), [`evaluation.py`](../rag_core/evaluation.py), [`observability.py`](../rag_core/observability.py), [`pipeline.py`](../rag_core/pipeline.py), [`utils.py`](../rag_core/utils.py) | Other course material | Mostly not |

### `app/` : the product

| File | Purpose |
|---|---|
| [`api.py`](../app/api.py) | The web service and its endpoints |
| [`auth.py`](../app/auth.py) | Turns `X-User-Id` into groups |
| [`settings.py`](../app/settings.py) | Database, queue and identity settings |
| [`db.py`](../app/db.py) | Saves and reads assessments |
| [`worker.py`](../app/worker.py) | Runs and resumes assessment jobs (called by the API; also an optional RQ worker) |
| [`ui.py`](../app/ui.py) | The Streamlit page |

### `data/` : the inputs

| File | Purpose |
|---|---|
| [`policies/*.md`](../data/policies/) | The fictional policy documents |
| [`policies/_metadata.json`](../data/policies/_metadata.json) | Access, status and trust for each document |
| [`requirements.yaml`](../data/requirements.yaml) | The machine-checkable rules |
| [`vendor_official_seeds.json`](../data/vendor_official_seeds.json) | Known official pages to try first |
| [`vendor_web/corpus.json`](../data/vendor_web/corpus.json) | A fictional vendor web, used only by tests |
| [`gold_set.json`](../data/gold_set.json) | Correct answers for the fictional vendors |
| [`gold_set_real.json`](../data/gold_set_real.json) | Hand-checked answers for 10 real vendors. Do not overwrite with program output |
| [`routing_gold.json`](../data/routing_gold.json) | Correct routes for sample questions |
| [`reason_faithfulness_labels.json`](../data/reason_faithfulness_labels.json) | 20 hand labels for calibrating the reason judge |

### `eval/`, `scripts/`, `tests/`

| File | Purpose |
|---|---|
| [`eval/run_eval.py`](../eval/run_eval.py) | Scores the system against the fictional gold set |
| [`eval/run_live_eval.py`](../eval/run_live_eval.py) | Scores it with the live LLM and live web |
| [`eval/run_routing_eval.py`](../eval/run_routing_eval.py) | Scores the router |
| [`eval/field_accuracy.py`](../eval/field_accuracy.py) | Compares a vendor profile with the real gold set |
| [`eval/reason_judge.py`](../eval/reason_judge.py) | Checks that the stated reasons match the evidence |
| [`scripts/check_setup.py`](../scripts/check_setup.py) | Setup checker (currently broken; see [Known issues](#12-known-issues)) |
| [`scripts/m2_cache_run.py`](../scripts/m2_cache_run.py) | Runs research against cached pages |
| [`scripts/m4_identity_ablation.py`](../scripts/m4_identity_ablation.py) | Shows what leaks in with the identity gate off |
| [`scripts/m5_cloud_smoke.py`](../scripts/m5_cloud_smoke.py) | Tests the Postgres and Redis connections |
| [`scripts/m6_ablation.py`](../scripts/m6_ablation.py) | Switches components off one at a time to measure their value |
| [`tests/conftest.py`](../tests/conftest.py) | Puts the tests in offline mode |
| [`tests/support/corpus_research.py`](../tests/support/corpus_research.py) | Research against the fictional web, for tests |
| `tests/test_*.py` | One file per area: matcher, policy RAG, router, research, red team, product, evaluation |

---

## 8. How to run it

### Install

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
cp .env.example .env                 # Windows: copy .env.example .env
```

Then open `.env` and fill in:

| Setting | Where to get it |
|---|---|
| `GROQ_API_KEY` | A Groq account |
| `TAVILY_API_KEY` | A Tavily account |
| `QDRANT_URL`, `QDRANT_API_KEY` | A Qdrant Cloud cluster. For local use, `QDRANT_URL=:memory:` runs Qdrant inside the program with no account |

### Run the tests (no keys needed)

```bash
python -m pytest -q
```

The tests switch themselves to offline mode: a stub replaces the LLM, Qdrant runs in memory, and research uses the fictional web.

### Ask from the command line

```bash
# A full assessment
python run_assessor.py "Can support use Notion for ticket notes?" --vendor Notion --domain notion.com --tier T3 --users 35

# A policy question
python run_assessor.py "Where must customer personal data be stored?"

# A vendor fact question
python run_assessor.py "Does Notion have SOC 2?" --vendor Notion --domain notion.com
```

Useful options:

| Option | Meaning |
|---|---|
| `--vendor`, `--domain` | The vendor's name and official website. The domain feeds the identity gate |
| `--tier T1\|T2\|T3` | The most sensitive data the tool will touch |
| `--users N` | How many people will use it |
| `--groups a,b` | The user's groups, for access control |
| `--interactive` | Ask for a decision in the terminal |
| `--decision approve\|reject\|pending` | Record a decision without asking |
| `--engine plain\|langgraph` | Which engine runs the steps |
| `--max-usd N` | Spending limit for this run |

These commands call Groq and Tavily, so they cost a small amount.

### Run the web app locally

Use two terminals:

```bash
uvicorn app.api:app --port 8000       # 1. the API
streamlit run app/ui.py                # 2. the web page
```

Set `VRA_INLINE_QUEUE=1` in `.env` so jobs run inside the API. Without it you also need Redis and a third terminal running `python -m app.worker`.

Then open the Streamlit page, pick a user in the sidebar, enter a vendor and question, and press **Assess**. When the status reaches `awaiting_approval`, use the form to approve or reject.

### Run with Docker

```bash
docker compose up --build
# open http://localhost/
```

---

## 9. Settings

All settings live in `.env`. The most useful ones:

| Setting | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `groq` | Which LLM service: groq, openai, gemini, anthropic, openrouter or custom |
| `LLM_MODEL` | provider default | The main model |
| `LLM_SMALL_MODEL` | (none) | A cheaper model for high-volume jobs such as claim extraction |
| `SEARCH_PROVIDER` | `tavily` | Web search. Only Tavily is supported |
| `QDRANT_URL` | (required) | Where policy vectors are stored |
| `VRA_MAX_USD` | `0.50` | Spending limit per run |
| `VRA_MAX_PAGES` | `8` | Maximum pages to read per run |
| `VRA_MAX_PARALLEL` | `6` | Research workers running at once |
| `VRA_MAX_PLAN_ITERATIONS` | `2` | Maximum research rounds |
| `VRA_LLM_PLAN` | `0` | `1` lets the LLM write the research plan |
| `VRA_PAGE_CACHE` | `0` | `1` reuses downloaded pages |
| `VRA_INLINE_QUEUE` | `0` | `1` runs jobs inside the API, with no Redis |
| `DATABASE_URL` | (none) | Postgres. Without it, a local SQLite file is used |
| `VRA_LLM_STUB` | (off) | `1` replaces the LLM with a stub. For tests only |

Four switches exist to measure whether a component is worth having. Leave them on: `VRA_IDENTITY_GATE`, `VRA_RERANKER`, `VRA_FRESHNESS_DECAY`, `VRA_INJECTION_CLASSIFIER`.

---

## 10. Tests and evaluation

Tests check that the code behaves. Evaluation measures how good the answers are.

| Command | What it measures | Pass mark |
|---|---|---|
| `python -m pytest -q` | 112 unit and end-to-end tests | All pass |
| `python eval/run_eval.py --strict` | Verdicts against the fictional gold set | High verdict accuracy, and a guess rate of 0 |
| `python eval/reason_judge.py --calibrate --strict` | Whether the reason judge agrees with 20 hand labels | 85% or more |
| `python eval/run_live_eval.py --strict` | Routing and real-vendor facts, with the live LLM and web | Routing 90%+, field accuracy 80%+ |
| `python scripts/m6_ablation.py` | The value of each component | Informational |

The **guess rate** is the most important number: how often the system said PASS or FAIL when the right answer was UNKNOWN or NEEDS_REVIEW. It must be zero.

The first three commands run in CI on every push. To run the two eval commands offline on your own machine, set these first:

```bash
export VRA_LLM_STUB=1 QDRANT_URL=":memory:" PYTHONIOENCODING=utf-8
```

Results are written to the `reports/` folder.

---

## 11. Deployment

The live setup is one small Google Cloud VM running Docker Compose.

```mermaid
flowchart LR
  B["Browser"] --> N["nginx :80"]
  N -->|"/"| UI["ui container<br/>Streamlit"]
  N -->|"/api/"| API["api container<br/>FastAPI"]
  UI --> API
  API --> G["Groq"]
  API --> T["Tavily"]
  API --> QD["Qdrant Cloud"]
  API --> PG["Neon Postgres"]
```

- Both app containers use the same image, started with different commands.
- Assessments run inside the API container. Paused runs (checkpoints) and report files are kept on Docker volumes, so they survive redeploys.
- Only nginx is open to the internet, on port 80.
- Pushing to `main` runs the tests. If they pass, GitHub Actions connects to the VM over SSH, pulls the code, rebuilds the containers and waits for `/api/health`.

Full instructions: [`deploy-gcp.md`](deploy-gcp.md).

---

## 12. Known issues

Found during a check of the project on 13 December 2026. The Redis worker problems found then were fixed on 14 December 2026 by removing the worker from the deployment.

| Issue | Effect | Workaround |
|---|---|---|
| The free Qdrant Cloud cluster is suspended after about a week without use | Every question fails with a server error | Reactivate the cluster in the Qdrant console |
| `/api/health` doesn't check Qdrant | A deploy can pass its health check while questions fail | Test with a real `/api/ask` call |
| `scripts/check_setup.py` imports a name that no longer exists | The script crashes | Use `python -m pytest -q` to check your setup |
| The README says `python run_assessor.py` runs offline | It now always uses live Tavily search | Use the tests for offline runs |
| `eval/reason_judge.py` prints a `≥` sign | It crashes in a Windows terminal | Set `PYTHONIOENCODING=utf-8` |
| `/api/ask` builds the whole policy index on every request | A policy question took about 50 seconds on the live server | None yet |

---

## 13. Where to read next

A good reading order for the code:

1. [`assessor/schemas.py`](../assessor/schemas.py) for the vocabulary.
2. `Pipeline.run_plain` in [`assessor/graph.py`](../assessor/graph.py) for the whole flow in 15 lines.
3. [`data/requirements.yaml`](../data/requirements.yaml) and [`assessor/matcher.py`](../assessor/matcher.py) for the rules.
4. [`assessor/policy_rag.py`](../assessor/policy_rag.py), then [`assessor/vendor_research.py`](../assessor/vendor_research.py).
5. [`app/api.py`](../app/api.py) and [`app/worker.py`](../app/worker.py) for the product.

Deeper documents on each part:

| Document | Topic |
|---|---|
| [`code-flow.md`](code-flow.md) | A shorter version of the workflow |
| [`user-guide.md`](user-guide.md) | Using the app as a reviewer |
| [`m1-policy-rag.md`](m1-policy-rag.md) | Policy search |
| [`m2-vendor-research.md`](m2-vendor-research.md) | Vendor research |
| [`m3-router-graders.md`](m3-router-graders.md) | Router and graders |
| [`m4-security.md`](m4-security.md) | Security layers |
| [`m5-product.md`](m5-product.md) | API, queue, UI |
| [`m6-evaluation.md`](m6-evaluation.md) | Evaluation and ablations |
| [`deploy-gcp.md`](deploy-gcp.md) | Deployment |
