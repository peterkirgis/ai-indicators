# ai-indicators

Tracking public sentiment toward AI through New York Times article comments (Nov 2022 – Nov 2026).

## Method

1. Pull all NYT articles with AI-related headlines via the Archive API (~2,500 articles)
2. Scrape reader comments for each article via the NYT community API (~258k comments). All top-level comments are collected; replies only as the API returns them inline (about two-thirds of replies)
3. Classify each comment's sentiment (positive/negative/neutral/irrelevant) and framing (tool/entity/neither) using Gemma 4 31B (reasoning enabled, via OpenRouter) — prompt/model v2 as of July 2026; the earlier Gemini 3 Flash series is archived in `data/sentiment_gemini3flash_v1.json` (per-comment agreement v1↔v2: 81% sentiment, monthly trend correlation r=0.94). Through June 2026 the model was served by Together; Together dropped it in September 2026, so July 2026 onward was labeled by other bf16/fp8 providers of the same model. On a 374-comment re-labeling check, sentiment agreement with the Together labels was 87%, with % negative unchanged, % positive ~1 pt lower and % neutral ~2–3 pts higher. November 2026 used the same bf16+fp8 filter, which by then left mainly fp8 providers; no consistency check against earlier labels was run for that month
4. Aggregate by month to track sentiment trends over time

Judge validation: `validate_judge.py` re-classifies a frozen 1,000-comment sample with a second model and reports Cohen's kappa + confusion matrices (outputs in `data/validation/`).

## Pipeline

```
python step1_extract_articles.py   # extract article URLs → data/articles.json
python step2_scrape_comments.py    # scrape comments     → data/comments.json
python step3_sentiment.py          # classify sentiment   → data/sentiment.json
python build_viewer.py             # build viewer         → docs/
```

## Key files

| File | Purpose |
|------|---------|
| `config.py` | Shared config, API keys (via `.env`), AI headline regex |
| `nyt_comments.py` | NYT comment scraping module |
| `step3_sentiment.py` | LLM sentiment/framing classifier with checkpointing |
| `build_viewer.py` | Builds interactive HTML viewer to `docs/` |
| `analysis.ipynb` | Sentiment trend visualizations |

## Viewer

Browse articles and comments with sentiment labels at the GitHub Pages site, or locally:

```
cd docs && python -m http.server 8000
```

The site loads its data from `docs/data-*.json`: one file per year through 2025, and one per quarter from 2026, because GitHub rejects files over 100 MB.

## Setup

Requires a `.env` file with:

```
NYT_API_KEY=...
OPENROUTER_API_KEY=...
```
