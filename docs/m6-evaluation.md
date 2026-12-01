# Milestone 6 — Evaluate, write it up, demo

Deep Search Module 10 / Lab 11 · Production RAG Module 10 / Lab 10

## What shipped

| Deliverable | Where |
|-------------|--------|
| Real gold **10 vendors × 8 fields** (URL + `checked_on`) | `data/gold_set_real.json` |
| Mix of clear pass / clear fail / messy | `case_kind` on each case |
| LLM-as-judge for reasons + **20** hand labels | `eval/reason_judge.py`, `data/reason_faithfulness_labels.json` |
| Ablations (identity, reranker, freshness, planner) | `scripts/m6_ablation.py` → `reports/m6_ablation.md` |
| CI | `.github/workflows/ci.yml` (`pytest` + `run_eval.py --strict` + judge calibrate) |
| Offline + live scorecards | `reports/eval_report.md`, `reports/live_eval_report.md` |

## Commands

```bash
# Unit tests (stub LLM + corpus fixtures; no live keys required)
$env:VRA_LLM_STUB='1'; $env:QDRANT_URL=':memory:'
python -m pytest -q

# Live real gold (Groq + Tavily + Qdrant)
$env:LLM_PROVIDER='groq'; $env:SEARCH_PROVIDER='tavily'
$env:VRA_MAX_PAGES='8'; $env:VRA_MAX_PLAN_ITERATIONS='2'
python eval/run_live_eval.py --strict --skip-routing --skip-policy
python eval/field_accuracy.py --gold data/gold_set_real.json
```

## Live field accuracy (2026-11-30)

Stack: `LLM_PROVIDER=groq`, `SEARCH_PROVIDER=tavily`, Qdrant for policy RAG. Experiment log: [`reports/live_eval_history.md`](../reports/live_eval_history.md).

| Metric | Result |
|--------|--------|
| `field_accuracy` (10×8 real gold) | **84% (67/80)** ≥ 80% ✅ |
| contamination | **0** ✅ |
| `routing_accuracy` (LLM) | **100% (30/30)** ≥ 90% ✅ |
| `policy_qa_hard` | **100%** ✅ |
| wall time | **246s** (prior ollama+ddgs run: 1594s) |

Research knobs that cleared the gate (do not soften gold):

| Knob | Value | Role |
|------|-------|------|
| `data/vendor_official_seeds.json` | per-domain hubs | Prefer real trust/compliance URLs over `trust.{d}/` guesses |
| `VRA_MAX_PAGES` | `8` | Cap on **successful** page reads (404/empty backfill) |
| `VRA_MAX_PLAN_ITERATIONS` | `2` | Second plan pass for remaining gaps |
| Rule extract + sibling hosts | — | Training / India / DPA / subprocessor phrases; `*.claude.com` ↔ Anthropic |
| Region/cert merge | union | Partial residency/cert pages combine instead of last-writer-wins |

## Ablation knobs

| Env | Default | Effect |
|-----|---------|--------|
| `VRA_IDENTITY_GATE` | `1` | Reject look-alike domains |
| `VRA_RERANKER` | `1` | Policy RAG reranker |
| `VRA_FRESHNESS_DECAY` | `1` | Half-life on claim scores |
| `VRA_LLM_PLAN` | `0` | LLM Plan Creator (slow); mock plan when off |
| `VRA_MAX_PAGES` | `8` (live) | Successful fetch+extract cap; CI may use lower |
| `VRA_MAX_PLAN_ITERATIONS` | `2` (live) | Plan retry depth |

## Demo checklist

1. **Offline:** run LedgerLens from CLI or UI (`SEARCH_PROVIDER=offline`) → show BLOCKED + quarantine.
2. **Scorecard:** open `reports/eval_report.md` (accuracy, guess rate, safety, cost, latency).
3. **Ablation:** show identity row in `reports/m6_ablation.md` (UK ISO leak when gate OFF).
4. **Live:** one real vendor (e.g. Notion) with `tavily`/`groq` → field scorecard in `reports/live_eval_report.md`; full history in `reports/live_eval_history.md`.
5. **Honest miss:** call out a messy case (Anthropic India via Bedrock vs direct API) from gold notes.
