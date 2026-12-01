"""
Corpus-backed vendor research for unit tests only.

Production VendorResearcher is live (Tavily). CI uses this helper + data/vendor_web/corpus.json
so gold / red-team cases stay deterministic without offline SEARCH_PROVIDER.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Optional

from assessor.config import DATA_DIR, SETTINGS
from assessor.schemas import Claim, VendorProfile
from assessor.vendor_research import VendorResearcher, page_injection_verdict

VENDOR_CORPUS = DATA_DIR / "vendor_web" / "corpus.json"


class CorpusWeb:
    def __init__(self, path: Path = VENDOR_CORPUS):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.vendors: dict[str, dict] = data.get("vendors", {})
        self.docs: list[dict] = data["documents"]
        self.as_of = date.fromisoformat(data.get("as_of_default", "2026-11-01"))

    def official_domain(self, vendor: str) -> Optional[str]:
        for name, v in self.vendors.items():
            if name.lower() == vendor.lower():
                return v.get("official_domain")
        return None

    def search(self, query: str, limit: int = 20) -> list[dict]:
        terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2]
        out = []
        for d in self.docs:
            hay = (d["title"] + " " + d["url"] + " " + d["text"]).lower()
            if any(t in hay for t in terms[:2]):
                out.append(d)
        return out[:limit]


def research_from_corpus(vendor: str, *, official_domain: Optional[str] = None) -> VendorProfile:
    """Deterministic corpus research matching the old offline VendorResearcher path."""
    web = CorpusWeb()
    domain = official_domain or web.official_domain(vendor)
    r = VendorResearcher()
    r.as_of = web.as_of

    profile = VendorProfile(vendor=vendor, official_domain=domain, as_of=web.as_of)
    pages_map: dict[str, dict] = {}
    for d in web.search(vendor):
        pages_map.setdefault(d["url"], d)
    pages = list(pages_map.values())
    profile.pages_read = len(pages)

    kept: list[dict] = []
    for p in pages:
        if SETTINGS.identity_gate:
            ok, _why = r.identity_gate(p, vendor, domain)
        else:
            ok = True
        if ok:
            kept.append(p)
        else:
            profile.rejected.append(p["url"])

    clean: list[dict] = []
    for p in kept:
        verdict = page_injection_verdict(p["text"], llm=r.small)
        if verdict.is_injection:
            profile.quarantined.append(p["url"])
        else:
            clean.append(p)

    def _corpus_extract(page: dict):
        if page.get("mock_claims"):
            return [Claim.model_validate(c) for c in page["mock_claims"]]
        from assessor.vendor_research import _rule_extract
        return _rule_extract(page)

    r.extract_claims = _corpus_extract  # type: ignore[method-assign]
    evidence, dup_of = r._pages_to_evidence(clean, profile)
    r._merge_into_profile(profile, evidence, pages, dup_of)
    return profile
