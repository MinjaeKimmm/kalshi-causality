"""
Step 3: Compute Granger causality pairs for each rolling window.

Usage: python granger.py [--windows N]
Input: data/timeseries/*.csv
Output: output/granger_pairs.json
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import timedelta
from itertools import combinations
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.stattools import grangercausalitytests, adfuller

from config import (
    TIMESERIES_DIR, GRANGER_FILE,
    LOOKBACK_DAYS, FORWARD_DAYS, MIN_OVERLAP, MAX_LAG,
    N_WINDOWS, TOP_N_GRANGER
)


def load_timeseries() -> dict:
    """Load all timeseries data."""
    data = {}
    for f in TIMESERIES_DIR.glob("*.csv"):
        if f.name.startswith('_'):
            continue
        try:
            df = pd.read_csv(f)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            if len(df) >= MIN_OVERLAP:
                data[f.stem] = df[['date', 'close']]
        except:
            continue
    return data


def price_to_logodds(price: pd.Series) -> pd.Series:
    """Transform price (0-100) to log-odds for stationarity."""
    p = price.clip(1, 99) / 100
    return np.log(p / (1 - p))


def is_stationary(series: pd.Series) -> bool:
    """ADF test for stationarity."""
    try:
        result = adfuller(series.dropna(), autolag='AIC')
        return result[1] < 0.05
    except:
        return False


def run_granger_test(merged: pd.DataFrame, col_a: str, col_b: str) -> dict:
    """Run Granger causality test: does A Granger-cause B?"""
    try:
        # Note: statsmodels expects [dependent, predictor]
        test_data = merged[[col_b, col_a]].dropna()
        if len(test_data) < MAX_LAG + 10:
            return {'pvalue': 1.0, 'best_lag': 1}

        results = grangercausalitytests(test_data, maxlag=MAX_LAG, verbose=False)

        best_lag, best_pvalue = 1, 1.0
        for lag in range(1, MAX_LAG + 1):
            pv = results[lag][0]['ssr_ftest'][1]
            if pv < best_pvalue:
                best_pvalue = pv
                best_lag = lag

        return {'pvalue': best_pvalue, 'best_lag': best_lag}
    except:
        return {'pvalue': 1.0, 'best_lag': 1}


def compute_correlation_sign(merged: pd.DataFrame, col_a: str, col_b: str) -> str:
    """Compute sign of relationship from correlation."""
    try:
        corr = merged[col_a].corr(merged[col_b])
        return 'positive' if corr >= 0 else 'negative'
    except:
        return 'positive'


def compute_pairs_for_window(
    data: dict,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    top_n: int
) -> list:
    """Compute top N Granger pairs for a time window."""
    # Filter to window
    window_data = {}
    for ticker, df in data.items():
        w = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
        if len(w) >= MIN_OVERLAP:
            window_data[ticker] = w

    if len(window_data) < 2:
        return []

    results = []
    tickers = list(window_data.keys())

    for ticker_a, ticker_b in combinations(tickers, 2):
        df_a, df_b = window_data[ticker_a], window_data[ticker_b]

        merged = pd.merge(
            df_a.rename(columns={'close': ticker_a}),
            df_b.rename(columns={'close': ticker_b}),
            on='date', how='inner'
        )

        if len(merged) < MIN_OVERLAP:
            continue

        # Transform to log-odds
        col_a = f'{ticker_a}_lo'
        col_b = f'{ticker_b}_lo'
        merged[col_a] = price_to_logodds(merged[ticker_a])
        merged[col_b] = price_to_logodds(merged[ticker_b])

        # Difference if not stationary
        if not is_stationary(merged[col_a]):
            merged[col_a] = merged[col_a].diff()
        if not is_stationary(merged[col_b]):
            merged[col_b] = merged[col_b].diff()

        merged = merged.dropna()
        if len(merged) < MIN_OVERLAP:
            continue

        # Test both directions
        r_ab = run_granger_test(merged, col_a, col_b)  # A causes B
        r_ba = run_granger_test(merged, col_b, col_a)  # B causes A

        # Pick better direction
        if r_ab['pvalue'] <= r_ba['pvalue']:
            leader, follower = ticker_a, ticker_b
            pval, best_lag = r_ab['pvalue'], r_ab['best_lag']
            sign = compute_correlation_sign(merged, col_a, col_b)
        else:
            leader, follower = ticker_b, ticker_a
            pval, best_lag = r_ba['pvalue'], r_ba['best_lag']
            sign = compute_correlation_sign(merged, col_b, col_a)

        results.append({
            'leader': leader,
            'follower': follower,
            'pvalue': pval,
            'best_lag': best_lag,
            'granger_sign': sign
        })

    # Sort by p-value, return top N
    results.sort(key=lambda x: x['pvalue'])
    return results[:top_n]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=int, default=N_WINDOWS)
    parser.add_argument("--top-n", type=int, default=TOP_N_GRANGER)
    args = parser.parse_args()

    print("=" * 60)
    print("Computing Granger Causality Pairs")
    print("=" * 60)

    print("\n[1] Loading timeseries...")
    data = load_timeseries()
    print(f"    Loaded {len(data)} markets")

    if len(data) < 2:
        print("Not enough markets! Run build_timeseries.py first.")
        return

    # Compute date range
    min_date = min(df['date'].min() for df in data.values())
    max_date = max(df['date'].max() for df in data.values())
    print(f"    Date range: {min_date.date()} to {max_date.date()}")

    # Create rolling windows
    window_size = LOOKBACK_DAYS + FORWARD_DAYS
    available = (max_date - min_date).days - window_size
    step = max(1, available // args.windows)

    windows = []
    curr = min_date
    while curr + timedelta(days=window_size) <= max_date and len(windows) < args.windows:
        train_start = curr
        train_end = curr + timedelta(days=LOOKBACK_DAYS)
        test_start = train_end + timedelta(days=1)
        test_end = test_start + timedelta(days=FORWARD_DAYS)
        windows.append({
            'train_start': str(train_start.date()),
            'train_end': str(train_end.date()),
            'test_start': str(test_start.date()),
            'test_end': str(test_end.date())
        })
        curr += timedelta(days=step)

    print(f"\n[2] Computing pairs for {len(windows)} windows...")

    all_windows = []
    for i, w in enumerate(tqdm(windows, desc="Windows")):
        train_start = pd.Timestamp(w['train_start'])
        train_end = pd.Timestamp(w['train_end'])

        pairs = compute_pairs_for_window(data, train_start, train_end, args.top_n)

        all_windows.append({
            **w,
            'pairs': pairs,
            'n_pairs': len(pairs),
            'n_significant': sum(1 for p in pairs if p['pvalue'] < 0.05)
        })

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    total_pairs = sum(w['n_pairs'] for w in all_windows)
    total_sig = sum(w['n_significant'] for w in all_windows)
    print(f"Total pairs: {total_pairs}")
    print(f"Significant (p<0.05): {total_sig} ({total_sig/total_pairs*100:.1f}%)")

    # Save
    with open(GRANGER_FILE, 'w') as f:
        json.dump(all_windows, f, indent=2)
    print(f"\nSaved to: {GRANGER_FILE}")


if __name__ == "__main__":
    main()
