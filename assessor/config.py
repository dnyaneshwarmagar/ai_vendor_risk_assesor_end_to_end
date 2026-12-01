"""
config.py — every setting in one place, read from .env.

Production defaults: Groq + Tavily + Qdrant Cloud. Copy .env.example to .env and set keys.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is in requirements.txt; this keeps `import assessor` working without it
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
POLICY_DIR = DATA_DIR / "policies"
REQUIREMENTS_FILE = DATA_DIR / "requirements.yaml"
GOLD_SET = DATA_DIR / "gold_set.json"  # fictional gold used only by tests/fixtures
GOLD_SET_REAL = DATA_DIR / "gold_set_real.json"
VENDOR_MEMORY_DIR = DATA_DIR / "vendor_memory"
CACHED_PAGES_DIR = ROOT / "cached_pages"
RUNS_DIR = ROOT / "runs"

# Production allowlists (no mock / ollama / offline / cache / ddgs).
ALLOWED_LLM_PROVIDERS = frozenset({"groq", "openai", "gemini", "anthropic", "openrouter", "custom"})
ALLOWED_SEARCH_PROVIDERS = frozenset({"tavily"})


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


@dataclass
class Settings:
    # --- LLM (default Groq) --------------------------------------------------
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "groq").lower())
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", ""))
    llm_small_model: str = field(default_factory=lambda: _env("LLM_SMALL_MODEL", ""))
    llm_temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.0))

    # --- Search (Tavily only) ------------------------------------------------
    search_provider: str = field(default_factory=lambda: _env("SEARCH_PROVIDER", "tavily").lower())
    tavily_api_key: str = field(default_factory=lambda: _env("TAVILY_API_KEY", ""))
    results_per_query: int = field(default_factory=lambda: _env_int("VRA_RESULTS_PER_QUERY", 3))

    # --- Agent behaviour -----------------------------------------------------
    as_of: date = field(default_factory=lambda: date.fromisoformat(_env("VRA_AS_OF", date.today().isoformat())))
    max_usd: float = field(default_factory=lambda: _env_float("VRA_MAX_USD", 0.50))
    max_parallel: int = field(default_factory=lambda: _env_int("VRA_MAX_PARALLEL", 6))
    max_plan_iterations: int = field(default_factory=lambda: _env_int("VRA_MAX_PLAN_ITERATIONS", 2))
    max_pages: int = field(default_factory=lambda: _env_int("VRA_MAX_PAGES", 8))
    # 1 = LLM Plan Creator; 0 = deterministic field plan (faster, same coverage).
    llm_plan: bool = field(default_factory=lambda: _env("VRA_LLM_PLAN", "0") == "1")
    verbose: bool = field(default_factory=lambda: _env("VRA_VERBOSE", "1") == "1")
    # Optional HTTP response cache under cached_pages/ (not a search provider).
    page_cache: bool = field(default_factory=lambda: _env("VRA_PAGE_CACHE", "0") == "1")
    use_vendor_memory: bool = field(default_factory=lambda: _env("VRA_VENDOR_MEMORY", "1") == "1")
    identity_gate: bool = field(default_factory=lambda: _env("VRA_IDENTITY_GATE", "1") == "1")
    injection_classifier: bool = field(default_factory=lambda: _env("VRA_INJECTION_CLASSIFIER", "1") == "1")
    use_reranker: bool = field(default_factory=lambda: _env("VRA_RERANKER", "1") == "1")
    freshness_decay: bool = field(default_factory=lambda: _env("VRA_FRESHNESS_DECAY", "1") == "1")

    # --- Qdrant (policy RAG dense vectors) -----------------------------------
    qdrant_url: str = field(default_factory=lambda: _env("QDRANT_URL", ""))
    qdrant_api_key: str = field(default_factory=lambda: _env("QDRANT_API_KEY", ""))
    qdrant_collection_prefix: str = field(
        default_factory=lambda: _env("QDRANT_COLLECTION_PREFIX", "vra_policy") or "vra_policy"
    )

    # --- Cost estimates ------------------------------------------------------
    price_in_per_mtok: float = field(default_factory=lambda: _env_float("PRICE_IN_PER_MTOK", 0.10))
    price_out_per_mtok: float = field(default_factory=lambda: _env_float("PRICE_OUT_PER_MTOK", 0.50))

    def resolved_llm(self) -> dict:
        """Translate LLM_PROVIDER into (base_url, api_key, model) for the OpenAI-compatible client."""
        p = self.llm_provider
        if p not in ALLOWED_LLM_PROVIDERS:
            raise ValueError(
                f"Unknown or unsupported LLM_PROVIDER={p!r}. "
                f"Use one of: {', '.join(sorted(ALLOWED_LLM_PROVIDERS))}."
            )
        table = {
            "openai":    ("https://api.openai.com/v1", _env("OPENAI_API_KEY"), "gpt-4o-mini"),
            "gemini":    ("https://generativelanguage.googleapis.com/v1beta/openai/", _env("GEMINI_API_KEY"), "gemini-2.0-flash"),
            "groq":      ("https://api.groq.com/openai/v1", _env("GROQ_API_KEY"), "openai/gpt-oss-20b"),
            "anthropic": ("https://api.anthropic.com/v1/", _env("ANTHROPIC_API_KEY"), "claude-haiku-5-5"),
            "openrouter": ("https://openrouter.ai/api/v1", _env("OPENROUTER_API_KEY"), "deepseek/deepseek-chat"),
            "custom":    (_env("LLM_BASE_URL", "http://localhost:8000/v1"), _env("LLM_API_KEY", "none"), ""),
        }
        base_url, api_key, default_model = table[p]
        if not api_key:
            raise ValueError(f"LLM_PROVIDER={p} needs an API key in .env (see .env.example).")
        return {"base_url": base_url, "api_key": api_key, "model": self.llm_model or default_model}

    def validate_runtime(self) -> None:
        """Fail fast on unsupported or incomplete production config."""
        if self.llm_provider not in ALLOWED_LLM_PROVIDERS:
            raise ValueError(f"Unsupported LLM_PROVIDER={self.llm_provider!r}")
        if self.search_provider not in ALLOWED_SEARCH_PROVIDERS:
            raise ValueError(
                f"Unsupported SEARCH_PROVIDER={self.search_provider!r}. Production requires tavily."
            )
        if not self.tavily_api_key:
            raise ValueError("TAVILY_API_KEY is required when SEARCH_PROVIDER=tavily.")
        if not self.qdrant_url:
            raise ValueError("QDRANT_URL is required for policy RAG.")
        # Ensure LLM credentials resolve.
        self.resolved_llm()


SETTINGS = Settings()
