"""
Step 3: Classify comment sentiment via OpenRouter (model set in config.py).

Reads data/comments.json, sends batches of comments to the LLM for
positive/negative/neutral classification, and writes data/sentiment.json.

Series history:
  v1 (Mar–Jul 2026):  prompt v1, google/gemini-3-flash-preview
                      → archived as data/sentiment_gemini3flash_v1.json
  v2 (Jul 2026– ):    prompt v2, google/gemma-4-31b-it (Together, reasoning=medium)
"""

import argparse
import json
import re
import time
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm.auto import tqdm

from config import (
    COMMENTS_PATH,
    COMMENT_BODY_MAX_CHARS,
    DATA_DIR,
    OPENROUTER_API_KEY,
    SENTIMENT_BATCH_SIZE,
    SENTIMENT_CHECKPOINT_PATH,
    SENTIMENT_CONCURRENCY,
    SENTIMENT_MODEL,
    SENTIMENT_PATH,
    SENTIMENT_PROVIDER,
    SENTIMENT_REASONING,
)

# Prompt v2 (July 2026). v1 (see git history) ran with gemini-3-flash-preview;
# v2 runs with gemma-4-31b-it + reasoning. Changes: attitude object includes the
# AI industry (symmetrically), evaluative-stance-not-prediction rule, broader
# agentive-language "entity" with an AI-as-actor test, mixed-comment tie-break,
# and few-shot examples drawn from cross-model disagreement cases.
SYSTEM_PROMPT = """\
You are a sentiment classifier. For each comment from a New York Times article \
about AI, classify the commenter's attitude toward AI and how they frame AI.

"AI" here means AI technology and systems AND the AI industry — the companies, \
labs, and executives building and deploying it.

Respond with a JSON object:
{"results": [{"id": <commentID>, "sentiment": "positive"|"negative"|"neutral"|"irrelevant", "framing": "tool"|"entity"|"neither", "confidence": "high"|"medium"|"low"}]}

Sentiment guide — the commenter's EVALUATIVE stance toward AI (welcome vs. oppose), \
not their prediction of what AI will achieve:
- "positive": Welcomes, praises, or is enthusiastic about AI, its benefits, or the people and companies building it.
- "negative": Fears, opposes, criticizes, or resents AI — including criticism of AI companies' AI-related conduct (hype, recklessness, data practices, deploying AI to cut jobs or squeeze customers).
- "neutral": Discusses AI without a clear evaluative stance, asks genuine questions, or predicts AI outcomes without signaling approval or dread. A confident prediction that AI will be powerful is not "positive" unless the commenter welcomes it, and not "negative" unless they dread it.
- "irrelevant": AI is not the target of the comment — off-topic politics, personal anecdotes, article style, or corporate criticism unrelated to AI conduct.
Mixed comments: choose the dominant stance; if genuinely balanced, use "neutral".

Framing guide — how the comment linguistically casts AI:
- "entity": AI appears as an actor — the subject of consequential action or mental states, e.g. "AI decides," "AI wants," "AI is coming for our jobs," "it learned to deceive," "AI will replace us." Agency metaphors count even if the commenter knows AI isn't sentient.
- "tool": Humans are the actors and AI is the instrument or object, e.g. "I use ChatGPT to...," "doctors can catch tumors with AI," "we must regulate this technology," "it's just software." Plain descriptions of using a chatbot ("I ask it questions and it answers") are "tool".
- "neither": The comment doesn't cast AI either way, or is irrelevant to AI.
If both framings appear, choose the one carrying the comment's main point.

Examples:
- "Congratulations, you've discovered taxation." (on retraining funds for AI-displaced workers) → irrelevant / neither — targets the proposal's economics, not AI.
- "Any rental company using AI to nickel-and-dime customers for every ding has lost my business." → negative / tool — AI-related corporate conduct.
- "My reaction is always the same: just watch AI do those things within a few years, better than humans." (resigned) → negative / entity — dread, despite predicting capability.
- "I ask ChatGPT questions after lectures and it explains things clearly." → positive / tool — welcomed, plain usage description.

Classify the commenter's attitude toward AI itself, not their opinion of the article.\
"""


def load_checkpoint() -> tuple[set, dict]:
    if SENTIMENT_CHECKPOINT_PATH.exists():
        data = json.loads(SENTIMENT_CHECKPOINT_PATH.read_text())
        sentiment_map = {int(k): v for k, v in data.get("results", {}).items()}
        completed = set(sentiment_map.keys())
        return completed, sentiment_map
    return set(), {}


def save_checkpoint(completed: set, sentiment_map: dict):
    SENTIMENT_CHECKPOINT_PATH.write_text(json.dumps({
        "count": len(completed),
        "results": {str(k): v for k, v in sentiment_map.items()},
    }))


def extract_json(content: str) -> dict:
    """Parse model output that may be wrapped in code fences or prose."""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(.*?)```", content, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass
    start, end = content.find("{"), content.rfind("}")
    if start != -1 and end > start:
        return json.loads(content[start : end + 1])
    raise json.JSONDecodeError("no JSON object found", content, 0)


def build_user_prompt(batch: list[tuple[dict, str]]) -> str:
    """Batch prompt with a section per article (batches may span articles)."""
    lines = []
    last_headline = None
    for c, headline in batch:
        if headline != last_headline:
            if last_headline is not None:
                lines.append("")
            lines.append(f'Comments from NYT article: "{headline}"')
            last_headline = headline
        body = (c["commentBody"] or "")[:COMMENT_BODY_MAX_CHARS]
        lines.append(f'Comment ID {c["commentID"]}: "{body}"')
    lines.append("\nRespond with JSON only.")
    return "\n".join(lines)


class FatalAPIError(RuntimeError):
    """Auth/credit failures that retrying cannot fix — abort the whole run."""


def classify_batch(batch: list[tuple[dict, str]]) -> list[dict]:
    """Send a batch of (comment, headline) pairs to the judge via OpenRouter."""
    if not OPENROUTER_API_KEY:
        raise RuntimeError(
            "OPENROUTER_API_KEY not set. Export it as an environment variable."
        )

    payload = {
        "model": SENTIMENT_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(batch)},
        ],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "max_tokens": 16000,
    }
    if SENTIMENT_REASONING != "off":
        payload["reasoning"] = {"effort": SENTIMENT_REASONING}
    if SENTIMENT_PROVIDER:
        # Pin serving for run-to-run consistency; some providers (e.g. Parasail)
        # return the answer inside `reasoning` with empty content.
        payload["provider"] = {"order": SENTIMENT_PROVIDER.split(","),
                               "allow_fallbacks": False}

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=180,
    )
    if response.status_code in (401, 402, 403):
        # Bad key, out of credits, or key spend limit reached
        raise FatalAPIError(f"HTTP {response.status_code}: {response.text[:200]}")
    response.raise_for_status()

    message = response.json()["choices"][0]["message"]
    try:
        parsed = extract_json(message.get("content") or "")
    except json.JSONDecodeError:
        # Some providers leak the answer into the reasoning channel
        parsed = extract_json(message.get("reasoning") or "")
    if isinstance(parsed, list):
        return parsed
    return parsed.get("results", [])


def chunk(lst, n):
    """Split list into chunks of size n."""
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def print_sample_results(articles: list, sentiment_map: dict, limit: int):
    """Print a readable summary of classified comments for manual review."""
    printed = 0
    for article in articles:
        article_printed = False
        for comment in article["comments"]:
            cid = comment["commentID"]
            if cid in sentiment_map:
                if not article_printed:
                    print(f"\n{'='*80}")
                    print(f"ARTICLE: {article['headline']}")
                    print(f"{'='*80}")
                    article_printed = True
                s = sentiment_map[cid]
                body = comment["commentBody"][:200]
                print(f"\n  [{s['sentiment'].upper():8s}] [framing: {s['framing']}] (confidence: {s['confidence']})")
                print(f"  {body}{'...' if len(comment['commentBody']) > 200 else ''}")
                printed += 1
                if printed >= limit:
                    return


def main():
    parser = argparse.ArgumentParser(description="Classify comment sentiment via OpenRouter")
    parser.add_argument("--limit", type=int, default=0,
                        help="Only classify this many comments (0 = all). Good for testing.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be sent without calling the API")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    articles = json.loads(COMMENTS_PATH.read_text())
    completed, sentiment_map = load_checkpoint()

    # Build flat list of (comment, headline) pairs needing classification
    work = []
    for article in articles:
        for comment in article["comments"]:
            if comment["commentID"] not in completed:
                work.append((comment, article["headline"]))

    total_comments = sum(len(a["comments"]) for a in articles)
    print(f"Total comments: {total_comments}")
    print(f"Already classified: {len(completed)}")
    print(f"Remaining: {len(work)}")

    if args.limit > 0:
        work = work[:args.limit]
        print(f"Limiting to: {len(work)} (--limit {args.limit})")

    print()

    if not work:
        print("All comments already classified!")
        if not SENTIMENT_PATH.exists():
            SENTIMENT_PATH.write_text(json.dumps(articles, indent=2, ensure_ascii=False))
        return

    if args.dry_run:
        batches = list(chunk(work, SENTIMENT_BATCH_SIZE))
        print(f"Would send {len(batches)} batches ({len(work)} comments) to {SENTIMENT_MODEL}")
        print(f"\nSample batch (first {min(SENTIMENT_BATCH_SIZE, len(work))} comments):")
        for c, headline in work[:SENTIMENT_BATCH_SIZE]:
            body = (c["commentBody"] or "")[:120]
            print(f"  [{c['commentID']}] ({headline[:50]}...) {body}...")
        return

    batches = list(chunk(work, SENTIMENT_BATCH_SIZE))
    backoff_delays = [5, 10, 30, 60]
    lock = threading.Lock()

    def process_batch(batch):
        for attempt in range(len(backoff_delays) + 1):
            try:
                return classify_batch(batch)
            except FatalAPIError:
                raise
            except Exception as e:
                if attempt < len(backoff_delays):
                    tqdm.write(f"  Attempt {attempt + 1} failed: {e}")
                    time.sleep(backoff_delays[attempt])
                else:
                    tqdm.write(f"  Failed after all retries — skipping batch. Last error: {e}")
                    return []

    with ThreadPoolExecutor(max_workers=SENTIMENT_CONCURRENCY) as executor:
        futures = {executor.submit(process_batch, batch): batch for batch in batches}
        try:
            for i, future in enumerate(tqdm(as_completed(futures), total=len(batches), desc="Classifying sentiment"), 1):
                results = future.result()
                with lock:
                    for r in results:
                        try:
                            cid = int(r.get("id"))
                        except (TypeError, ValueError):
                            continue
                        sentiment_map[cid] = {
                            "sentiment": r.get("sentiment", "neutral"),
                            "framing": r.get("framing", "neither"),
                            "confidence": r.get("confidence", "low"),
                        }
                        completed.add(cid)
                    # Checkpoint JSON is ~10 MB at full scale; don't rewrite it
                    # after every one of ~7k batches
                    if i % 10 == 0 or i == len(batches):
                        save_checkpoint(completed, sentiment_map)
        except KeyboardInterrupt:
            print("\n\nInterrupted! Progress has been saved.")
            save_checkpoint(completed, sentiment_map)
            sys.exit(0)
        except FatalAPIError as e:
            executor.shutdown(wait=False, cancel_futures=True)
            with lock:
                save_checkpoint(completed, sentiment_map)
            print(f"\n\nFATAL: {e}")
            print("Progress saved; fix the key/credits and re-run to resume.")
            sys.exit(1)

    # Print readable sample for review
    print_sample_results(articles, sentiment_map, limit=min(len(work), 50))

    # Merge sentiment into article structure
    for article in articles:
        for comment in article["comments"]:
            cid = comment["commentID"]
            if cid in sentiment_map:
                comment["sentiment"] = sentiment_map[cid]["sentiment"]
                comment["framing"] = sentiment_map[cid]["framing"]
                comment["confidence"] = sentiment_map[cid]["confidence"]

    SENTIMENT_PATH.write_text(json.dumps(articles, indent=2, ensure_ascii=False))

    classified = sum(
        1 for a in articles for c in a["comments"] if "sentiment" in c
    )
    print(f"\nDone! {classified}/{total_comments} comments classified.")
    print(f"Saved to {SENTIMENT_PATH}")


if __name__ == "__main__":
    main()
