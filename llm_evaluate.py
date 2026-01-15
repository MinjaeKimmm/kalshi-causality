"""
Step 4: LLM evaluation of Granger pairs for causal mechanisms.

Usage: python llm_evaluate.py
Input: output/granger_pairs.json, data/events.csv
Output: output/llm_cache.json
"""
import os
import json
import asyncio
import pandas as pd
from tqdm.asyncio import tqdm_asyncio
from dotenv import load_dotenv

load_dotenv()

from openai import AsyncOpenAI

from config import (
    GRANGER_FILE, LLM_CACHE_FILE, EVENTS_FILE,
    LLM_MODEL, LLM_MAX_CONCURRENT, STRENGTH_WEIGHTS
)


def load_granger_pairs() -> list:
    """Load Granger pairs from JSON."""
    if not GRANGER_FILE.exists():
        return []
    with open(GRANGER_FILE) as f:
        return json.load(f)


def load_event_titles() -> dict:
    """Load ticker -> title mapping."""
    if not EVENTS_FILE.exists():
        return {}
    df = pd.read_csv(EVENTS_FILE)
    return dict(zip(df['ticker'], df['title']))


def load_llm_cache() -> dict:
    """Load existing LLM cache."""
    if LLM_CACHE_FILE.exists():
        with open(LLM_CACHE_FILE) as f:
            return json.load(f)
    return {}


def save_llm_cache(cache: dict):
    """Save LLM cache."""
    with open(LLM_CACHE_FILE, 'w') as f:
        json.dump(cache, f, indent=2)


def get_cache_key(leader: str, follower: str) -> str:
    """Generate cache key for a pair."""
    return f"{leader}|{follower}"


async def evaluate_pair(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    leader: str,
    follower: str,
    titles: dict,
    cache: dict
) -> dict:
    """Evaluate a single pair with LLM."""
    cache_key = get_cache_key(leader, follower)

    # Return cached if exists
    if cache_key in cache:
        return {**cache[cache_key], 'from_cache': True}

    title_a = titles.get(leader, leader)
    title_b = titles.get(follower, follower)

    prompt = f"""Analyze this prediction market event pair for causal relationship:

Leader: {title_a}
Follower: {title_b}

Assess:
1. Is there a real economic/causal mechanism (not just correlation)?
2. Strength: high/medium/low/none
3. Sign: positive (same direction) or negative (opposite)

Respond in JSON:
{{
    "has_mechanism": true/false,
    "strength": "high/medium/low/none",
    "sign": "positive/negative",
    "reason": "brief explanation"
}}

Be skeptical - many statistical correlations are spurious."""

    async with semaphore:
        try:
            response = await client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content
            result = json.loads(content) if content else {}

            evaluation = {
                'has_mechanism': result.get('has_mechanism', False),
                'strength': result.get('strength', 'none'),
                'sign': result.get('sign', 'positive'),
                'reason': result.get('reason', ''),
                'score': STRENGTH_WEIGHTS.get(result.get('strength', 'none'), 0)
            }

            # Cache it
            cache[cache_key] = evaluation
            return {**evaluation, 'from_cache': False}

        except Exception as e:
            # Default on error - permissive (assume mechanism exists)
            # This matches the original behavior
            return {
                'has_mechanism': True,
                'strength': 'medium',
                'sign': 'positive',
                'reason': f'Error: {str(e)[:50]}',
                'score': 0.6,
                'from_cache': False
            }


async def main_async():
    print("=" * 60)
    print("LLM Evaluation of Granger Pairs")
    print("=" * 60)

    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not set!")
        print("Create a .env file with: OPENAI_API_KEY=sk-...")
        return

    print(f"\n[1] Loading data...")
    windows = load_granger_pairs()
    titles = load_event_titles()
    cache = load_llm_cache()

    if not windows:
        print("No Granger pairs! Run granger.py first.")
        return

    print(f"    Windows: {len(windows)}")
    print(f"    Titles: {len(titles)}")
    print(f"    Cached evaluations: {len(cache)}")

    # Collect unique pairs to evaluate
    unique_pairs = set()
    for w in windows:
        for p in w.get('pairs', []):
            key = get_cache_key(p['leader'], p['follower'])
            unique_pairs.add((p['leader'], p['follower'], key))

    # Filter out already cached
    to_evaluate = [(l, f) for l, f, k in unique_pairs if k not in cache]
    print(f"\n[2] Pairs to evaluate: {len(to_evaluate)} (of {len(unique_pairs)} unique)")

    if not to_evaluate:
        print("    All pairs already cached!")
        return

    # Evaluate
    print(f"\n[3] Running LLM evaluation (model: {LLM_MODEL})...")
    client = AsyncOpenAI()
    semaphore = asyncio.Semaphore(LLM_MAX_CONCURRENT)

    tasks = [
        evaluate_pair(client, semaphore, leader, follower, titles, cache)
        for leader, follower in to_evaluate
    ]

    results = await tqdm_asyncio.gather(*tasks, desc="Evaluating")

    # Count results
    new_cached = sum(1 for r in results if not r.get('from_cache', True))
    with_mechanism = sum(1 for r in results if r.get('has_mechanism', False))

    print(f"\n    New evaluations: {new_cached}")
    print(f"    With mechanism: {with_mechanism} ({with_mechanism/len(results)*100:.1f}%)")

    # Save cache
    save_llm_cache(cache)
    print(f"\n[4] Saved cache: {LLM_CACHE_FILE}")
    print(f"    Total cached: {len(cache)}")


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
