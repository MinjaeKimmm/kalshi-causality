"""
Step 2: Build daily OHLCV timeseries from raw trades.

Usage: python build_timeseries.py
Input: data/trades/*.csv
Output: data/timeseries/*.csv
"""
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import Optional, Dict

from config import (
    TRADES_DIR, TIMESERIES_DIR,
    MIN_LIFESPAN_DAYS, MIN_UNIQUE_DAYS, MIN_TOTAL_TRADES
)


def load_trades(trades_file: Path) -> Optional[pd.DataFrame]:
    """Load and preprocess raw trades."""
    try:
        df = pd.read_csv(trades_file)
        if df.empty:
            return None

        df['timestamp'] = pd.to_datetime(df['created_time'], utc=True)
        df['date'] = df['timestamp'].dt.date

        # Extract price and volume
        if 'yes_price' in df.columns:
            df['price'] = df['yes_price']
        elif 'price' in df.columns:
            pass
        else:
            return None

        df['volume'] = df.get('count', 1)

        return df[['timestamp', 'date', 'price', 'volume']]
    except:
        return None


def check_coverage(df: pd.DataFrame) -> Dict:
    """Check if market has sufficient data."""
    min_date = df['timestamp'].min()
    max_date = df['timestamp'].max()
    lifespan_days = (max_date - min_date).days
    unique_days = df['date'].nunique()
    total_trades = len(df)
    price_range = df['price'].max() - df['price'].min()

    passes = (
        lifespan_days >= MIN_LIFESPAN_DAYS and
        unique_days >= MIN_UNIQUE_DAYS and
        total_trades >= MIN_TOTAL_TRADES and
        price_range > 0
    )

    return {
        'lifespan_days': lifespan_days,
        'unique_days': unique_days,
        'total_trades': total_trades,
        'price_range': price_range,
        'passes': passes
    }


def compute_daily_ohlcv(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate trades to daily OHLCV."""
    trades_df = trades_df.sort_values('timestamp')

    daily = trades_df.groupby('date').agg({
        'price': ['first', 'max', 'min', 'last'],
        'volume': 'sum',
        'timestamp': 'count'
    }).reset_index()

    daily.columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'trade_count']
    daily['date'] = pd.to_datetime(daily['date'])

    return daily


def fill_gaps(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill gaps (weekends, holidays)."""
    if daily_df.empty:
        return daily_df

    full_range = pd.date_range(
        start=daily_df['date'].min(),
        end=daily_df['date'].max(),
        freq='D'
    )

    daily_df = daily_df.set_index('date').reindex(full_range)
    daily_df[['open', 'high', 'low', 'close']] = daily_df[['open', 'high', 'low', 'close']].ffill()
    daily_df[['volume', 'trade_count']] = daily_df[['volume', 'trade_count']].fillna(0)

    daily_df = daily_df.reset_index().rename(columns={'index': 'date'})
    daily_df = daily_df.dropna(subset=['close'])

    return daily_df


def add_features(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features."""
    df = daily_df.copy()
    df['return'] = df['close'].pct_change()
    df['change'] = df['close'] - df['open']
    df['ma_5'] = df['close'].rolling(5, min_periods=1).mean()
    df['ma_20'] = df['close'].rolling(20, min_periods=1).mean()
    df['volatility_5'] = df['return'].rolling(5, min_periods=1).std()
    return df


def process_market(trades_file: Path) -> Optional[Dict]:
    """Process a single market."""
    ticker = trades_file.stem.replace('trades_', '')

    trades_df = load_trades(trades_file)
    if trades_df is None:
        return None

    coverage = check_coverage(trades_df)
    if not coverage['passes']:
        return None

    daily_df = compute_daily_ohlcv(trades_df)
    daily_df = fill_gaps(daily_df)
    daily_df = add_features(daily_df)

    output_file = TIMESERIES_DIR / f"{ticker}.csv"
    daily_df.to_csv(output_file, index=False)

    return {
        'ticker': ticker,
        'days': len(daily_df),
        'first_date': str(daily_df['date'].min().date()),
        'last_date': str(daily_df['date'].max().date()),
        **coverage
    }


def main():
    print("=" * 60)
    print("Building Daily Timeseries")
    print("=" * 60)

    print(f"\nFilters:")
    print(f"  Min lifespan: {MIN_LIFESPAN_DAYS} days")
    print(f"  Min unique trading days: {MIN_UNIQUE_DAYS}")
    print(f"  Min total trades: {MIN_TOTAL_TRADES}")

    trade_files = list(TRADES_DIR.glob("trades_*.csv"))
    print(f"\n[1] Found {len(trade_files)} trade files")

    if not trade_files:
        print("No trade files! Run fetch_data.py first.")
        return

    print("\n[2] Building timeseries...")
    results = []

    for trades_file in tqdm(trade_files, desc="Processing"):
        result = process_market(trades_file)
        if result:
            results.append(result)

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    print(f"Total trade files: {len(trade_files)}")
    print(f"Passed filters: {len(results)} ({len(results)/len(trade_files)*100:.1f}%)")

    if results:
        df = pd.DataFrame(results)
        print(f"\nDate range: {df['first_date'].min()} to {df['last_date'].max()}")
        print(f"Avg lifespan: {df['lifespan_days'].mean():.0f} days")
        print(f"Avg unique trading days: {df['unique_days'].mean():.0f}")

        # Save summary
        summary_file = TIMESERIES_DIR / "_summary.csv"
        df.to_csv(summary_file, index=False)
        print(f"\nOutput: {TIMESERIES_DIR}/")
        print(f"Summary: {summary_file}")


if __name__ == "__main__":
    main()
