"""
Validate the LLM sentiment judge by re-classifying a random sample of
already-classified comments with a second model and measuring agreement.

The second model sees the exact same system prompt / rubric as the production
judge (Gemini 3 Flash), so this measures model agreement on the task rather
than prompt variation.

Usage:
    python validate_judge.py                     # sample 1000, classify, report
    python validate_judge.py --sample 25         # quick smoke test (1 request)
    python validate_judge.py --report-only       # recompute report from saved results
    python validate_judge.py --reasoning off     # disable the reasoning parameter

    # The run used for the July 2026 validation (the :free pool was congested,
    # and Parasail mishandles reasoning + JSON mode — Together serves it right):
    python validate_judge.py --model google/gemma-4-31b-it --provider Together

Outputs (data/validation/, gitignored):
    sample.json            — the frozen random sample (flash labels + text)
    judge_checkpoint.json  — second-model labels, saved after every batch
    results.json           — merged per-comment records for analysis
"""

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import requests

from config import COMMENT_BODY_MAX_CHARS, DATA_DIR, OPENROUTER_API_KEY, SENTIMENT_PATH
from step3_sentiment import SYSTEM_PROMPT, extract_json

VALIDATION_DIR = DATA_DIR / "validation"
SAMPLE_PATH = VALIDATION_DIR / "sample.json"
CHECKPOINT_PATH = VALIDATION_DIR / "judge_checkpoint.json"
RESULTS_PATH = VALIDATION_DIR / "results.json"

DEFAULT_MODEL = "google/gemma-4-31b-it:free"
MIN_SECONDS_BETWEEN_REQUESTS = 3.2  # free models are capped at ~20 req/min

SENTIMENT_LABELS = ["positive", "negative", "neutral", "irrelevant"]
FRAMING_LABELS = ["tool", "entity", "neither"]


# ── Sampling ───────────────────────────────────────────────────────────

def build_sample(n: int, seed: int) -> list[dict]:
    """Draw a uniform random sample of classified comments from sentiment.json."""
    articles = json.loads(SENTIMENT_PATH.read_text())
    pool = []
    for a in articles:
        for c in a["comments"]:
            if "sentiment" in c:
                pool.append({
                    "commentID": c["commentID"],
                    "body": (c["commentBody"] or "")[:COMMENT_BODY_MAX_CHARS],
                    "headline": a["headline"],
                    "month": a["month"],
                    "flash": {
                        "sentiment": c["sentiment"],
                        "framing": c.get("framing", ""),
                        "confidence": c.get("confidence", ""),
                    },
                })
    rng = random.Random(seed)
    sample = rng.sample(pool, min(n, len(pool)))
    # Group by article so batches can share headline context like production
    sample.sort(key=lambda r: (r["headline"], r["commentID"]))
    return sample


def load_or_create_sample(n: int, seed: int) -> list[dict]:
    if SAMPLE_PATH.exists():
        sample = json.loads(SAMPLE_PATH.read_text())
        print(f"Loaded frozen sample: {len(sample)} comments ({SAMPLE_PATH})")
        if len(sample) < n:
            print(f"  (smaller than --sample {n}; delete {SAMPLE_PATH} to redraw)")
        return sample
    sample = build_sample(n, seed)
    SAMPLE_PATH.write_text(json.dumps(sample, indent=2, ensure_ascii=False))
    print(f"Drew new sample: {len(sample)} comments (seed={seed}) → {SAMPLE_PATH}")
    return sample


# ── Second-model classification ────────────────────────────────────────

def build_user_prompt(batch: list[dict]) -> str:
    """Batch prompt with per-article sections, mirroring the production format."""
    lines = []
    last_headline = None
    for r in batch:
        if r["headline"] != last_headline:
            if last_headline is not None:
                lines.append("")
            lines.append(f'Comments from NYT article: "{r["headline"]}"')
            last_headline = r["headline"]
        lines.append(f'Comment ID {r["commentID"]}: "{r["body"]}"')
    lines.append("\nRespond with JSON only.")
    return "\n".join(lines)


_last_request_at = 0.0


def throttled_post(payload: dict) -> requests.Response:
    """POST to OpenRouter, keeping under the free-tier requests/min cap."""
    global _last_request_at
    wait = _last_request_at + MIN_SECONDS_BETWEEN_REQUESTS - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_request_at = time.monotonic()
    return requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=180,
    )


def classify_batch(batch: list[dict], model: str, reasoning: str,
                   provider: str | None) -> dict[int, dict]:
    """Classify one batch; returns {commentID: {sentiment, framing, confidence}}."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(batch)},
        ],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "max_tokens": 16000,
    }
    if reasoning != "off":
        payload["reasoning"] = {"effort": reasoning}
    if provider:
        # Providers differ in how they handle reasoning + JSON mode (e.g.
        # Parasail returns the answer inside `reasoning` with empty content);
        # pinning also keeps serving consistent across the whole run.
        payload["provider"] = {"order": provider.split(","), "allow_fallbacks": False}

    resp = throttled_post(payload)
    if resp.status_code == 429:
        retry_after = float(resp.headers.get("Retry-After", 15))
        raise RuntimeError(f"rate limited (429); retry after {retry_after:.0f}s")
    resp.raise_for_status()
    data = resp.json()
    if "choices" not in data:
        raise RuntimeError(f"unexpected response: {json.dumps(data)[:300]}")

    message = data["choices"][0]["message"]
    content = message.get("content") or ""
    try:
        parsed = extract_json(content)
    except json.JSONDecodeError:
        # Some providers leak the answer into the reasoning channel
        parsed = extract_json(message.get("reasoning") or "")
    results = parsed if isinstance(parsed, list) else parsed.get("results", [])

    valid_ids = {r["commentID"] for r in batch}
    out = {}
    for r in results:
        try:
            cid = int(r.get("id"))
        except (TypeError, ValueError):
            continue
        if cid not in valid_ids:
            continue
        sentiment = str(r.get("sentiment", "")).lower()
        framing = str(r.get("framing", "")).lower()
        if sentiment not in SENTIMENT_LABELS:
            continue
        out[cid] = {
            "sentiment": sentiment,
            "framing": framing if framing in FRAMING_LABELS else "neither",
            "confidence": str(r.get("confidence", "")).lower(),
        }
    return out


def chunk(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def run_classification(sample: list[dict], model: str, reasoning: str,
                       batch_size: int, provider: str | None):
    judged: dict[int, dict] = {}
    if CHECKPOINT_PATH.exists():
        judged = {int(k): v for k, v in json.loads(CHECKPOINT_PATH.read_text()).items()}
        print(f"Resuming: {len(judged)} already judged")

    remaining = [r for r in sample if r["commentID"] not in judged]
    if not remaining:
        print("All sampled comments already judged.")
        return judged

    batches = list(chunk(remaining, batch_size))
    print(f"Classifying {len(remaining)} comments in {len(batches)} batches "
          f"(model={model}, reasoning={reasoning}, provider={provider or 'auto'})\n")

    backoff = [10, 20, 45, 90]
    for i, batch in enumerate(batches, 1):
        got: dict[int, dict] = {}
        for attempt in range(len(backoff) + 1):
            try:
                got = classify_batch(batch, model, reasoning, provider)
                break
            except Exception as e:
                if attempt < len(backoff):
                    print(f"  batch {i}: attempt {attempt + 1} failed ({e}); "
                          f"retrying in {backoff[attempt]}s")
                    time.sleep(backoff[attempt])
                else:
                    print(f"  batch {i}: failed after all retries — skipping")
        judged.update(got)
        CHECKPOINT_PATH.write_text(
            json.dumps({str(k): v for k, v in judged.items()}))

        done = [r for r in sample if r["commentID"] in judged]
        agree = sum(1 for r in done
                    if judged[r["commentID"]]["sentiment"] == r["flash"]["sentiment"])
        print(f"  batch {i}/{len(batches)}: +{len(got)}/{len(batch)} judged "
              f"| running sentiment agreement {agree}/{len(done)} "
              f"({agree / max(len(done), 1) * 100:.1f}%)")

    missing = [r["commentID"] for r in sample if r["commentID"] not in judged]
    if missing:
        print(f"\n{len(missing)} comments still unjudged "
              f"(dropped ids or failed batches); re-run to retry them.")
    return judged


# ── Agreement analysis ─────────────────────────────────────────────────

def cohen_kappa(pairs: list[tuple[str, str]], labels: list[str]) -> float:
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def confusion(pairs: list[tuple[str, str]], labels: list[str]) -> dict:
    cm = {a: {b: 0 for b in labels} for a in labels}
    for a, b in pairs:
        cm[a][b] += 1
    return cm


def print_confusion(cm: dict, labels: list[str], row_name: str, col_name: str):
    w = max(len(l) for l in labels) + 2
    header = " " * w + "".join(f"{l:>{w}}" for l in labels) + f"{'total':>{w}}"
    print(f"    rows = {row_name}, cols = {col_name}")
    print("    " + header)
    for a in labels:
        row_total = sum(cm[a].values())
        cells = "".join(f"{cm[a][b]:>{w}}" for b in labels)
        print(f"    {a:<{w}}{cells}{row_total:>{w}}")


def report(sample: list[dict], judged: dict[int, dict], model: str, reasoning: str):
    records = []
    for r in sample:
        g = judged.get(r["commentID"])
        if g:
            records.append({**r, "judge2": g})
    RESULTS_PATH.write_text(json.dumps(records, indent=2, ensure_ascii=False))

    n = len(records)
    print(f"\n{'=' * 72}")
    print(f"JUDGE VALIDATION — gemini-3-flash-preview vs {model}")
    print(f"reasoning={reasoning} | n={n} judged of {len(sample)} sampled")
    print(f"{'=' * 72}")

    for dim, labels in [("sentiment", SENTIMENT_LABELS), ("framing", FRAMING_LABELS)]:
        pairs = [(r["flash"][dim], r["judge2"][dim]) for r in records]
        agree = sum(1 for a, b in pairs if a == b)
        kappa = cohen_kappa(pairs, labels)
        print(f"\n── {dim.upper()} ──")
        print(f"    agreement: {agree}/{n} ({agree / n * 100:.1f}%)   "
              f"Cohen's kappa: {kappa:.3f}")
        print_confusion(confusion(pairs, labels), labels, "flash", "gemma")
        print("    per-label agreement (flash's label → % gemma agrees):")
        for l in labels:
            sub = [(a, b) for a, b in pairs if a == l]
            if sub:
                pct = sum(1 for a, b in sub if a == b) / len(sub) * 100
                print(f"      {l:<11} {pct:5.1f}%  (n={len(sub)})")

    print("\n── agreement by flash confidence (sentiment) ──")
    by_conf = defaultdict(list)
    for r in records:
        by_conf[r["flash"]["confidence"] or "unknown"].append(
            r["flash"]["sentiment"] == r["judge2"]["sentiment"])
    for conf in ["high", "medium", "low", "unknown"]:
        if by_conf.get(conf):
            v = by_conf[conf]
            print(f"    {conf:<8} {sum(v) / len(v) * 100:5.1f}%  (n={len(v)})")

    print(f"\nPer-comment records → {RESULTS_PATH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--reasoning", default="medium",
                        choices=["off", "low", "medium", "high"])
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--provider", default=None,
                        help="Pin OpenRouter provider routing (comma-separated order)")
    parser.add_argument("--tag", default="",
                        help="Suffix for checkpoint/results files, e.g. 'promptv2' "
                             "(the frozen sample is always shared)")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    if args.tag:
        global CHECKPOINT_PATH, RESULTS_PATH
        CHECKPOINT_PATH = VALIDATION_DIR / f"judge_checkpoint_{args.tag}.json"
        RESULTS_PATH = VALIDATION_DIR / f"results_{args.tag}.json"

    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    sample = load_or_create_sample(args.sample, args.seed)

    if args.report_only:
        judged = {int(k): v for k, v in json.loads(CHECKPOINT_PATH.read_text()).items()}
    else:
        if not OPENROUTER_API_KEY:
            raise RuntimeError("OPENROUTER_API_KEY not set")
        judged = run_classification(sample, args.model, args.reasoning,
                                    args.batch_size, args.provider)

    report(sample, judged, args.model, args.reasoning)


if __name__ == "__main__":
    main()
