# Milestone 1 — Production-grade policy library

## What changed

- Copied course [`rag_core/`](../rag_core/) into the project.
- [`assessor/policy_rag.py`](../assessor/policy_rag.py) now uses **hybrid BM25 + vectors (RRF)** and a **cross-encoder reranker**, with ACL / archived / draft / untrusted / injection filters **before** ranking.
- Dense vectors live in **Qdrant** ([`rag_core/qdrant_store.py`](../rag_core/qdrant_store.py)); BM25 stays local and fuses via RRF.
- Policy answers use **Groq** (or another cloud OpenAI-compatible provider); extractive mode remains the fallback on LLM/grader failure.
- Fixed gold case **`pq-who-approves`** (AI-5.1 over SEC-7.1) via hybrid + rerank + heading overlap boost.
- Added three policies: incident-response runbook, 2027 draft (`status: draft`), business-continuity policy — plus three gold questions.

## Qdrant (required)

| Env | Purpose |
|-----|---------|
| `QDRANT_URL` | Cloud URL, `http://localhost:6333`, `path:./data/qdrant`, or `:memory:` |
| `QDRANT_API_KEY` | Cloud API key (empty for local/CI) |
| `QDRANT_COLLECTION_PREFIX` | Default `vra_policy`; collection = `{prefix}_{embedder_fingerprint}` |

App/dev: use [Qdrant Cloud](https://cloud.qdrant.io). CI: ephemeral `qdrant/qdrant` service on port 6333. Local without Cloud/Docker: `QDRANT_URL=:memory:` (still the Qdrant client). With Docker:

```bash
docker run --rm -p 6333:6333 qdrant/qdrant
```

ACL / status / trust filters are applied as Qdrant **payload pre-filters** on the dense search; BM25 uses the same filter DSL on the in-process chunk mirror.

## Local setup

```bash
# .env
LLM_PROVIDER=groq
GROQ_API_KEY=...
SEARCH_PROVIDER=tavily
TAVILY_API_KEY=...
EMBEDDER=wordllama   # optional; default
QDRANT_URL=https://….aws.cloud.qdrant.io:6333
QDRANT_API_KEY=...
```

## Verify

```bash
python -m pytest tests -q
python eval/run_eval.py
```

Expect: all assessment metrics at threshold; **policy_qa soft and hard at 100%**, including `pq-who-approves`.
