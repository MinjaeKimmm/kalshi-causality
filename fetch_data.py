"""
Step 1: Fetch raw trade data from Kalshi API.

Usage: python fetch_data.py [--category CATEGORY]
Output: data/trades/*.csv, data/events.csv
"""
import asyncio
import aiohttp
import pandas as pd
import requests
from tqdm import tqdm
from typing import List, Dict

from config import (
    KALSHI_API_URL, FETCH_CATEGORY, MIN_TRADES, MAX_CONCURRENT,
    TRADES_DIR, EVENTS_FILE
)


def get_all_trades_sync(ticker: str) -> pd.DataFrame:
    """Fetch all trades for a ticker (handles pagination)."""
    all_trades = []
    cursor = None

    while True:
        params = {"ticker": ticker, "limit": 1000}
        if cursor:
            params["cursor"] = cursor

        resp = requests.get(f"{KALSHI_API_URL}/markets/trades", params=params)
        if resp.status_code != 200:
            break

        data = resp.json()
        trades = data.get("trades", [])
        if not trades:
            break

        all_trades.extend(trades)
        cursor = data.get("cursor")
        if not cursor:
            break

    if not all_trades:
        return pd.DataFrame()

    df = pd.DataFrame(all_trades)
    if 'created_time' in df.columns:
        df['created_time'] = pd.to_datetime(df['created_time'])
    return df


async def fetch_events(session: aiohttp.ClientSession) -> List[Dict]:
    """Fetch all events from Kalshi."""
    all_events = []
    cursor = None

    while True:
        params = {"limit": 200}
        if cursor:
            params["cursor"] = cursor

        async with session.get(f"{KALSHI_API_URL}/events", params=params) as resp:
            if resp.status != 200:
                break
            data = await resp.json()
            events = data.get("events", [])
            if not events:
                break
            all_events.extend(events)
            cursor = data.get("cursor")
            if not cursor:
                break

    return all_events


async def fetch_markets(session: aiohttp.ClientSession, event_ticker: str) -> List[Dict]:
    """Fetch markets for an event."""
    params = {"event_ticker": event_ticker, "limit": 200}
    try:
        async with session.get(f"{KALSHI_API_URL}/markets", params=params) as resp:
            if resp.status == 200:
                data = await resp.json()
                return data.get("markets", [])
    except:
        pass
    return []


async def process_event(
    session: aiohttp.ClientSession,
    event: Dict,
    semaphore: asyncio.Semaphore
) -> List[Dict]:
    """Process a single event: fetch all its markets and trades."""
    async with semaphore:
        event_ticker = event.get("event_ticker", "")
        title = event.get("title", "")
        category = event.get("category", "")

        results = []
        markets = await fetch_markets(session, event_ticker)

        for market in markets:
            ticker = market.get("ticker", "")
            if not ticker:
                continue

            # Skip if already fetched
            trades_file = TRADES_DIR / f"trades_{ticker}.csv"
            if trades_file.exists():
                try:
                    df = pd.read_csv(trades_file)
                    if len(df) >= MIN_TRADES:
                        results.append({
                            'ticker': ticker,
                            'title': market.get("title", title),
                            'category': category,
                            'trade_count': len(df),
                            'status': 'existing'
                        })
                except:
                    pass
                continue

            # Fetch trades (sync to avoid rate limits)
            try:
                trades_df = get_all_trades_sync(ticker)
                if trades_df is None or trades_df.empty or len(trades_df) < MIN_TRADES:
                    continue

                trades_df.to_csv(trades_file, index=False)
                results.append({
                    'ticker': ticker,
                    'title': market.get("title", title),
                    'category': category,
                    'trade_count': len(trades_df),
                    'status': 'fetched'
                })
                print(f"  + {ticker}: {len(trades_df)} trades")

            except Exception as e:
                print(f"  - {ticker}: {str(e)[:40]}")

        return results


async def main_async(category: str):
    """Main async fetch routine."""
    print("=" * 60)
    print(f"Fetching {category} Trades from Kalshi")
    print("=" * 60)

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    async with aiohttp.ClientSession() as session:
        # Get all events
        print("\n[1] Fetching events...")
        all_events = await fetch_events(session)
        print(f"    Total events: {len(all_events)}")

        # Filter to category
        filtered = [e for e in all_events if e.get('category') == category]
        print(f"    {category} events: {len(filtered)}")

        if not filtered:
            print(f"No {category} events found!")
            return

        # Process events
        print(f"\n[2] Fetching trades...")
        all_results = []

        for event in tqdm(filtered, desc="Events"):
            results = await process_event(session, event, semaphore)
            all_results.extend(results)

            # Save progress
            if all_results:
                pd.DataFrame(all_results).to_csv(EVENTS_FILE, index=False)

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    if all_results:
        df = pd.DataFrame(all_results)
        df.to_csv(EVENTS_FILE, index=False)
        print(f"Total markets: {len(df)}")
        print(f"Total trades: {df['trade_count'].sum():,}")
        print(f"New fetched: {len(df[df['status'] == 'fetched'])}")
        print(f"Already had: {len(df[df['status'] == 'existing'])}")
        print(f"\nSaved to: {EVENTS_FILE}")
    else:
        print("No markets found!")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Fetch Kalshi trades")
    parser.add_argument("--category", default=FETCH_CATEGORY, help="Category to fetch")
    args = parser.parse_args()

    asyncio.run(main_async(args.category))


if __name__ == "__main__":
    main()
