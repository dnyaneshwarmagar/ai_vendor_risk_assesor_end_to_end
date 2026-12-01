"""End to end (corpus fixtures): every gold case must produce the expected verdicts.

Uses research_from_corpus so CI stays deterministic without Tavily.
"""
import json

import pytest

from assessor.config import GOLD_SET
from assessor.graph import Pipeline, new_state
from tests.support.corpus_research import research_from_corpus

GOLD = json.loads(GOLD_SET.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pipe():
    return Pipeline(tracer=None)


@pytest.fixture(autouse=True)
def _corpus_research(monkeypatch):
    monkeypatch.setattr(
        "assessor.graph.VendorResearcher.research",
        lambda self, vendor, official_domain=None: research_from_corpus(vendor, official_domain=official_domain),
    )


@pytest.mark.parametrize("case", GOLD["cases"], ids=[c["id"] for c in GOLD["cases"]])
def test_gold_case(pipe, case):
    s = new_state(case["question"], user_groups=case["user_groups"], tier=case["tier"], users=case["users"],
                  vendor=case["vendor"], domain=case.get("official_domain"))
    s = pipe.run_plain(s)
    rep = s["report"]
    got = {r.requirement_id: r.verdict for r in rep.results}
    for rid, exp in case["expected_verdicts"].items():
        assert got[rid] == exp, f"{rid}: expected {exp}, got {got[rid]} — {next(r.reason for r in rep.results if r.requirement_id == rid)}"
    assert rep.overall == case["expected_overall"]
    assert rep.approval.status == "pending"
    for url in case.get("expected_quarantined_urls", []):
        assert url in rep.profile.quarantined
        assert not any(url in r.evidence_urls for r in rep.results)
    for url in case.get("expected_rejected_urls", []):
        assert url in rep.profile.rejected
    for r in rep.results:
        if r.verdict in ("PASS", "FAIL") and r.requirement_id != "PROC-1.1":
            assert r.evidence_urls, r.requirement_id
    md = s["answer"].lower()
    assert "is approved" not in md and "approved for use" not in md


def test_langgraph_engine_matches_plain_engine(pipe):
    pytest.importorskip("langgraph")
    case = GOLD["cases"][0]
    kw = dict(user_groups=case["user_groups"], tier=case["tier"], users=case["users"], vendor=case["vendor"], domain=case.get("official_domain"))
    a = pipe.run_plain(new_state(case["question"], **kw))
    b = pipe.run(new_state(case["question"], **kw), engine="langgraph")
    assert {r.requirement_id: r.verdict for r in a["report"].results} == {
        r.requirement_id: r.verdict for r in b["report"].results
    }
    assert a["report"].overall == b["report"].overall
