"""Load environment variables and config.yaml."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RANK_RAW_DIR = RAW_DIR / "rank"
API_RAW_DIR = RAW_DIR / "api"
COMMENTS_RAW_DIR = RAW_DIR / "comments"
EXPORTS_DIR = DATA_DIR / "exports"
TRAINING_DIR = DATA_DIR / "training"
MODELS_DIR = DATA_DIR / "models"
DB_PATH = DATA_DIR / "bangumi.sqlite"
CONFIG_YAML_PATH = PROJECT_ROOT / "config.yaml"

load_dotenv(PROJECT_ROOT / ".env")

# LLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "google")
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or None
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")

# Comma-separated fallback models when primary returns 503/429 (google provider only)
_fallback_raw = os.getenv("LLM_FALLBACK_MODELS", "gemini-2.5-flash,gemini-2.0-flash")
LLM_FALLBACK_MODELS = [m.strip() for m in _fallback_raw.split(",") if m.strip()]

# Async concurrency for batch annotation (google provider). Semaphore size.
LLM_CONCURRENCY = int(os.getenv("LLM_CONCURRENCY", "30"))

# Thinking budget for Gemini "thinking" models (e.g. gemini-3.5-flash / 2.5-flash).
#   ""   -> model default (thinking ON, slower but more nuanced)
#   "0"  -> disable thinking (much faster + cheaper, recommended for annotation)
#   ">0" -> cap thinking tokens
_thinking_raw = os.getenv("LLM_THINKING_BUDGET", "").strip()
LLM_THINKING_BUDGET = int(_thinking_raw) if _thinking_raw else None

# Crawler env overrides
SLEEP_MIN = float(os.getenv("SLEEP_MIN", "2"))
SLEEP_MAX = float(os.getenv("SLEEP_MAX", "5"))


def _load_yaml() -> dict[str, Any]:
    if not CONFIG_YAML_PATH.exists():
        return {}
    with CONFIG_YAML_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


_CONFIG = _load_yaml()

SCORE_RELIABILITY = _CONFIG.get("score_reliability", {})
QUADRANT_THRESHOLDS = _CONFIG.get("quadrant_thresholds", {})
CRAWLER_CONFIG = _CONFIG.get("crawler", {})

USER_AGENT = CRAWLER_CONFIG.get(
    "user_agent", "BangumiReviewAnalyzer/0.1 contact: local-research"
)
CRAWLER_TIMEOUT = int(CRAWLER_CONFIG.get("timeout", 20))
CRAWLER_MAX_RETRIES = int(CRAWLER_CONFIG.get("max_retries", 5))
DEFAULT_SLEEP_MIN = float(CRAWLER_CONFIG.get("sleep_min", SLEEP_MIN))
DEFAULT_SLEEP_MAX = float(CRAWLER_CONFIG.get("sleep_max", SLEEP_MAX))

BANGUMI_BASE_URL = "https://bangumi.tv"
BANGUMI_API_BASE_URL = "https://api.bgm.tv"


def ensure_data_dirs() -> None:
    """Create data directories if missing."""
    for d in (DATA_DIR, RANK_RAW_DIR, API_RAW_DIR, COMMENTS_RAW_DIR, EXPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def fix_ssl_cert_env() -> None:
    """Git Bash / conda 有时把 SSL_CERT_FILE 指到不存在的路径,会导致 HF/httpx 下载失败。"""
    for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        path = os.environ.get(var)
        if path and not Path(path).is_file():
            os.environ.pop(var, None)
    if not os.environ.get("SSL_CERT_FILE"):
        try:
            import certifi

            os.environ["SSL_CERT_FILE"] = certifi.where()
        except ImportError:
            pass
