"""Milestone 5 — queue, durable human gate, ACL, observability."""

from __future__ import annotations

import os

import pytest

# Stub LLM + inline queue before app imports.
os.environ["VRA_LLM_STUB"] = "1"
os.environ["LLM_PROVIDER"] = "groq"
os.environ["GROQ_API_KEY"] = "test-stub"
os.environ["SEARCH_PROVIDER"] = "tavily"
os.environ["TAVILY_API_KEY"] = "test-stub"
os.environ["QDRANT_URL"] = ":memory:"
os.environ["VRA_INLINE_QUEUE"] = "1"
os.environ["DATABASE_URL"] = ""
os.environ["VRA_SQLITE_PATH"] = str(
    __import__("pathlib").Path("data") / "test_assessor_m5.db"
)
os.environ["VRA_CHECKPOINT_PATH"] = str(
    __import__("pathlib").Path("data") / "test_langgraph_m5.sqlite"
)


@pytest.fixture(autouse=True)
def _clean_db(tmp_path, monkeypatch):
    db_path = tmp_path / "assessor.db"
    cp_path = tmp_path / "checkpoints.sqlite"
    monkeypatch.setenv("VRA_SQLITE_PATH", str(db_path))
    monkeypatch.setenv("VRA_CHECKPOINT_PATH", str(cp_path))
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("VRA_INLINE_QUEUE", "1")
    from app import settings as app_settings
    from assessor import graph as graph_mod

    app_settings.SQLITE_PATH = db_path
    app_settings.CHECKPOINT_PATH = cp_path
    app_settings.DATABASE_URL = ""
    app_settings.FORCE_INLINE_QUEUE = True
    graph_mod.CHECKPOINT_SQLITE = cp_path
    yield


def test_groups_derived_from_identity_not_client():
    from app.auth import groups_for_user

    assert "security" in groups_for_user("alice")
    assert groups_for_user("guest") == ["public"]
    assert groups_for_user("unknown-person") == ["public"]


def test_assessment_pauses_then_approve_survives_new_pipeline(monkeypatch):
    from assessor import vendor_research as vr
    from app import db
    from app.worker import resume_assessment_job, run_assessment_job

    from tests.support.corpus_research import research_from_corpus

    monkeypatch.setattr(
        vr.VendorResearcher,
        "research",
        lambda self, vendor, official_domain=None: research_from_corpus(vendor, official_domain=official_domain),
    )

    db.migrate()
    run_id = "test-m5-ledger-001"
    payload = {
        "run_id": run_id,
        "thread_id": run_id,
        "question": "Can support use LedgerLens AI for tickets?",
        "vendor": "LedgerLens AI",
        "official_domain": "ledgerlens.example",
        "tier": "T3",
        "users": 35,
        "requested_by": "reviewer",
        "user_groups": ["public", "employees", "security"],
    }
    out = run_assessment_job(payload)
    assert out["status"] == "awaiting_approval"
    row = db.get_assessment(run_id)
    assert row["status"] == "awaiting_approval"
    assert row["overall"] in ("BLOCKED", "CONDITIONAL", "READY_FOR_APPROVAL")

    # BLOCKED cannot be approved; other outcomes can — exercise the reject path either way.
    if row["overall"] == "BLOCKED":
        with pytest.raises(PermissionError):
            resume_assessment_job(run_id, "approve", "A. Reviewer")

    # Reject resumes the checkpointer in a fresh Pipeline instance (simulates restart).
    approval = resume_assessment_job(run_id, "reject", "A. Reviewer", comment="Too risky")
    assert approval["status"] == "rejected"
    assert approval["decided_by"] == "A. Reviewer"
    done = db.get_assessment(run_id)
    assert done["status"] == "completed"
    assert done["approval_json"]["status"] == "rejected"


def test_vendor_history_and_observability():
    from app import db
    from app.worker import resume_assessment_job, run_assessment_job

    db.migrate()
    for i, overall_hint in enumerate(("a", "b")):
        run_id = f"test-m5-hist-{i}"
        run_assessment_job({
            "run_id": run_id,
            "thread_id": run_id,
            "question": "Can support use LedgerLens AI?",
            "vendor": "LedgerLens AI",
            "official_domain": "ledgerlens.example",
            "tier": "T3",
            "users": 10,
            "requested_by": "alice",
            "user_groups": ["public", "employees", "security"],
        })
        resume_assessment_job(run_id, "reject", "alice")
    hist = db.list_vendor_history("LedgerLens AI", limit=10)
    assert len(hist) >= 2
    obs = db.observability_summary(limit=20)
    assert obs["n"] >= 2
    assert "p50" in obs["duration_s"]


def test_api_assess_does_not_accept_client_groups():
    from fastapi.testclient import TestClient

    from app.api import AssessBody, app

    # Body model has no user_groups field
    assert "user_groups" not in AssessBody.model_fields

    client = TestClient(app)
    # Health works without redis
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["ok"] is True


def test_health_inline_queue_never_touches_redis(monkeypatch):
    """Inline mode must not spend hosted-Redis requests (Upstash quota) on health checks."""
    from fastapi.testclient import TestClient

    from app import api

    def _boom():
        raise AssertionError("Redis must not be contacted in inline mode")

    monkeypatch.setattr(api, "_redis", _boom)
    body = TestClient(api.app).get("/health").json()
    assert body["queue"] == "inline"
    assert body["redis"] is False
    assert body["redis_error"] is None
    assert api._queue() is None


def test_ask_redirects_assessment_questions_before_any_research(monkeypatch):
    """/ask must answer 'use POST /assess' without first paying for (slow) vendor research."""
    from fastapi.testclient import TestClient

    from app import api
    from assessor import vendor_research as vr

    def _no_research(self, vendor, official_domain=None):
        raise AssertionError("/ask must not research before redirecting to /assess")

    monkeypatch.setattr(vr.VendorResearcher, "research", _no_research)
    r = TestClient(api.app).post(
        "/ask", json={"question": "Can our support team use LedgerLens AI to summarise customer tickets?"}
    )
    assert r.status_code == 400
    assert "/assess" in r.json()["detail"]


def test_ask_answers_who_must_approve_instead_of_refusing():
    from fastapi.testclient import TestClient

    from app import api

    r = TestClient(api.app).post(
        "/ask", json={"question": "Who must approve a tool that handles customer data?"},
        headers={"X-User-Id": "alice"},
    )
    assert r.status_code == 200
    assert r.json()["route"] == "policy"


def test_report_after_approval_keeps_research_cost_and_excludes_wait(monkeypatch):
    """Resuming after the human decision must not reset cost/LLM calls or count the wait as run time."""
    import time

    from assessor import vendor_research as vr
    from app import db
    from app.worker import resume_assessment_job, run_assessment_job

    from tests.support.corpus_research import research_from_corpus

    def _charged_research(self, vendor, official_domain=None):
        self.budget.charge(10_000, 2_000)  # stands in for the research LLM calls
        return research_from_corpus(vendor, official_domain=official_domain)

    monkeypatch.setattr(vr.VendorResearcher, "research", _charged_research)
    db.migrate()
    run_id = "test-m5-cost-001"
    run_assessment_job({
        "run_id": run_id, "thread_id": run_id,
        "question": "Can support use LedgerLens AI for tickets?",
        "vendor": "LedgerLens AI", "official_domain": "ledgerlens.example",
        "tier": "T3", "users": 5, "requested_by": "alice",
        "user_groups": ["public", "employees", "security"],
    })
    paused = db.get_assessment(run_id)
    assert paused["cost_usd"] > 0

    time.sleep(2.0)  # the human takes a while to decide
    resume_assessment_job(run_id, "reject", "alice")
    rep = db.get_assessment(run_id)["report_json"]
    assert rep["llm_calls"] >= 1
    assert rep["cost_usd"] >= paused["cost_usd"]
    assert rep["duration_s"] < paused["duration_s"] + 1.5, "waiting for the human must not count as run time"
