"""Shared configuration for the NYT AI sentiment pipeline."""

import os
import re
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not installed; rely on shell-exported env vars

# ── Paths ──────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent / "data"
ARCHIVE_CACHE_DIR = DATA_DIR / "archive_cache"
ARTICLES_PATH = DATA_DIR / "articles.json"
COMMENTS_PATH = DATA_DIR / "comments.json"
COMMENTS_CHECKPOINT_PATH = DATA_DIR / "comments_checkpoint.json"
SENTIMENT_PATH = DATA_DIR / "sentiment.json"
SENTIMENT_CHECKPOINT_PATH = DATA_DIR / "sentiment_checkpoint.json"

# ── API Keys ───────────────────────────────────────────────────────────
NYT_API_KEY = os.environ.get("NYT_API_KEY", "")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")

# ── NYT Archive API ───────────────────────────────────────────────────
START_MONTH = "2022-11"
END_MONTH = "2026-11"
ARCHIVE_SLEEP_S = 6.0  # seconds between Archive API requests

# ── Comment scraping ──────────────────────────────────────────────────
COMMENT_DELAY_S = 1.0  # seconds between articles
COMMENT_SORT = "recommended"

# ── Sentiment classification ──────────────────────────────────────────
SENTIMENT_BATCH_SIZE = 25
SENTIMENT_CONCURRENCY = 20   # parallel API requests
SENTIMENT_MODEL = "google/gemma-4-31b-it"  # v1 series used google/gemini-3-flash-preview
SENTIMENT_PROVIDER = "Crusoe"  # pin OpenRouter routing; empty string = auto. Through Jun 2026: Together (dropped gemma-4-31b-it Sep 2026). Jul–Oct 2026 were labeled via scratch/run_step3.py with a bf16+fp8 provider pool (Novita also dropped it by Nov 2026). Nov 2026 used the same filter, by then mainly fp8 providers, with no consistency check; as of Dec 2026 Crusoe no longer lists its quantization, so that filter skips it
SENTIMENT_REASONING = "medium"   # off | low | medium | high
COMMENT_BODY_MAX_CHARS = 500  # truncate for sentiment prompt

# ── AI headline detection (from notebook) ─────────────────────────────
STRICT_TERMS = [
    r"(?<!\w)AI(?!\w)",
    r"(?<!\w)A\.I\.?(?!\w)",
    r"artificial intelligence",
]
STRICT_PATTERN = re.compile("|".join(f"(?:{t})" for t in STRICT_TERMS), re.IGNORECASE)

# Phrases that match the AI pattern but aren't about AI (the artist Ai Weiwei,
# the U.S.A.I.D. agency). Stripped before matching.
FALSE_POSITIVE_PATTERN = re.compile(r"Ai\s+Weiwei|U\.?S\.?A\.?I\.?D", re.IGNORECASE)


def mentions_ai(headline: str) -> bool:
    """Return True if headline mentions AI-like terms."""
    cleaned = FALSE_POSITIVE_PATTERN.sub("", headline or "")
    return bool(STRICT_PATTERN.search(cleaned))
