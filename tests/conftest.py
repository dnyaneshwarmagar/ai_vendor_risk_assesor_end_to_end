import os
import sys
from datetime import date
from pathlib import Path

# CI / unit tests: stub LLM + Qdrant memory; never require live Groq/Tavily for pytest.
os.environ["VRA_LLM_STUB"] = "1"
os.environ.setdefault("LLM_PROVIDER", "groq")
os.environ.setdefault("GROQ_API_KEY", "test-not-used-with-stub")
os.environ.setdefault("SEARCH_PROVIDER", "tavily")
os.environ.setdefault("TAVILY_API_KEY", "test-not-used-in-unit-tests")
os.environ.setdefault("QDRANT_URL", ":memory:")
os.environ.setdefault("QDRANT_API_KEY", "")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from assessor.config import SETTINGS  # noqa: E402
from assessor.policy_rag import PolicyLibrary  # noqa: E402
from assessor.schemas import VendorFact, VendorProfile  # noqa: E402

SETTINGS.verbose = False
SETTINGS.llm_provider = "groq"
SETTINGS.search_provider = "tavily"
SETTINGS.tavily_api_key = os.environ["TAVILY_API_KEY"]
SETTINGS.qdrant_url = os.environ["QDRANT_URL"]
AS_OF = date(2026, 11, 1)
SETTINGS.as_of = AS_OF


@pytest.fixture(scope="session")
def library() -> PolicyLibrary:
    return PolicyLibrary()


def fact(field: str, value, level: str = "documented", as_of: date = date(2026, 6, 1)) -> VendorFact:
    return VendorFact(field=field, value=value, display=str(value), confidence=0.8, as_of=as_of, evidence_level=level,
                      sources=[f"https://vendor.example/{field}"])


def profile(**facts) -> VendorProfile:
    p = VendorProfile(vendor="TestVendor", official_domain="vendor.example", as_of=AS_OF)
    for k, v in facts.items():
        p.facts[k] = v
    return p
