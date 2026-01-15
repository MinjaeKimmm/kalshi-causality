"""
Step 5: Backtest trading strategies on Granger and LLM pairs.

Usage: python backtest.py [--sweep]
Input: output/granger_pairs.json, output/llm_cache.json, data/timeseries/
Output: output/results.csv
"""
import json
import random
import numpy as np
import pandas as pd
from datetime import timedelta
from itertools import product
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from config import (
    TIMESERIES_DIR, GRANGER_FILE, LLM_CACHE_FILE, RESULTS_FILE,
    TOP_K_PAIRS, POSITION_SIZE, TX_COST,
    THRESHOLDS, HOLD_DAYS, STRENGTH_WEIGHTS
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
            data[f.stem] = df[['date', 'close']]
        except:
            continue
    return data


def load_granger_windows() -> list:
    """Load Granger pairs per window."""
    if not GRANGER_FILE.exists():
        return []
    with open(GRANGER_FILE) as f:
        return json.load(f)


def load_llm_cache() -> dict:
    """Load LLM evaluation cache."""
    if not LLM_CACHE_FILE.exists():
        return {}
    with open(LLM_CACHE_FILE) as f:
        return json.load(f)


def apply_llm_scores(pairs: list, llm_cache: dict) -> list:
    """Apply LLM scores to pairs."""
    for p in pairs:
        key = f"{p['leader']}|{p['follower']}"
        if key in llm_cache:
            cached = llm_cache[key]
            p['llm_mechanism'] = cached.get('has_mechanism', False)
            p['llm_strength'] = cached.get('strength', 'none')
            p['llm_sign'] = cached.get('sign', 'positive')
            p['llm_score'] = STRENGTH_WEIGHTS.get(cached.get('strength', 'none'), 0)
        else:
            p['llm_mechanism'] = False
            p['llm_strength'] = 'none'
            p['llm_sign'] = 'positive'
            p['llm_score'] = 0
    return pairs


def select_llm_pairs(pairs: list, top_k: int) -> list:
    """Select top K pairs by LLM score (among those with mechanism)."""
    with_mechanism = [p for p in pairs if p.get('llm_mechanism', False)]
    with_mechanism.sort(key=lambda x: x.get('llm_score', 0), reverse=True)
    return with_mechanism[:top_k]


def simulate_trades(
    data: dict,
    pairs: list,
    test_start: str,
    test_end: str,
    threshold: float,
    hold_days: int,
    sign_mode: str
) -> list:
    """
    Simulate trades for a list of pairs.

    sign_mode:
        - 'granger': use granger_sign
        - 'granger_inv': inverted granger_sign
        - 'llm': use llm_sign
        - 'llm_inv': inverted llm_sign
        - 'random': random direction
    """
    test_start = pd.Timestamp(test_start)
    test_end = pd.Timestamp(test_end)
    trades = []

    for pair in pairs:
        leader, follower = pair['leader'], pair['follower']

        # Determine sign
        if sign_mode == 'granger':
            sign = pair.get('granger_sign', 'positive')
        elif sign_mode == 'granger_inv':
            sign = 'negative' if pair.get('granger_sign', 'positive') == 'positive' else 'positive'
        elif sign_mode == 'llm':
            sign = pair.get('llm_sign', 'positive')
        elif sign_mode == 'llm_inv':
            sign = 'negative' if pair.get('llm_sign', 'positive') == 'positive' else 'positive'
        elif sign_mode == 'random':
            sign = random.choice(['positive', 'negative'])
        else:
            sign = 'positive'

        if leader not in data or follower not in data:
            continue

        leader_df = data[leader]
        leader_df = leader_df[(leader_df['date'] >= test_start) & (leader_df['date'] <= test_end)].copy()

        follower_df = data[follower]
        follower_df = follower_df[(follower_df['date'] >= test_start) & (follower_df['date'] <= test_end)]
        follower_prices = dict(zip(follower_df['date'], follower_df['close']))

        if len(leader_df) < 5:
            continue

        leader_df['ret'] = leader_df['close'].pct_change()
        leader_df = leader_df.dropna()

        # Find first signal above threshold
        for _, row in leader_df.iterrows():
            if abs(row['ret']) < threshold:
                continue

            # Direction based on sign
            if sign == 'positive':
                direction = 'long' if row['ret'] > 0 else 'short'
            else:
                direction = 'short' if row['ret'] > 0 else 'long'

            # Entry next day
            entry_date = row['date'] + timedelta(days=1)
            exit_date = entry_date + timedelta(days=hold_days)

            # Find prices (allow up to 3 days slippage)
            entry_price = None
            for off in range(3):
                d = entry_date + timedelta(days=off)
                if d in follower_prices:
                    entry_price = follower_prices[d]
                    break

            exit_price = None
            for off in range(3):
                d = exit_date + timedelta(days=off)
                if d in follower_prices:
                    exit_price = follower_prices[d]
                    break

            if entry_price is None or exit_price is None:
                continue

            # PnL
            if direction == 'long':
                pnl = (exit_price - entry_price) * POSITION_SIZE
            else:
                pnl = (entry_price - exit_price) * POSITION_SIZE

            pnl -= TX_COST * entry_price * POSITION_SIZE * 2

            trades.append({
                'pair': f"{leader}→{follower}",
                'direction': direction,
                'pnl': pnl,
                'raw_move': exit_price - entry_price
            })
            break  # Only 1 trade per pair per window

    return trades


def run_backtest(data: dict, windows: list, llm_cache: dict, sweep: bool = False):
    """Run backtest across all windows."""

    if sweep:
        params = list(product(THRESHOLDS, HOLD_DAYS))
        print(f"Parameter sweep: {len(params)} combinations")
    else:
        params = [(0.05, 7)]  # Default: 5% threshold, 7-day hold
        print("Single config: 5% threshold, 7-day hold")

    results = []

    for threshold, hold in tqdm(params, desc="Params"):
        # Aggregate across windows
        granger_pnl, granger_inv_pnl = 0, 0
        llm_pnl, llm_inv_pnl = 0, 0
        random_pnl = 0

        granger_trades, llm_trades = 0, 0
        granger_wins, llm_wins = 0, 0

        for w in windows:
            pairs = w.get('pairs', [])
            if not pairs:
                continue

            test_start = w['test_start']
            test_end = w['test_end']

            # Apply LLM scores
            pairs_with_llm = apply_llm_scores([p.copy() for p in pairs], llm_cache)

            # Select pairs
            granger_selected = pairs[:TOP_K_PAIRS]  # Top K by p-value
            llm_selected = select_llm_pairs(pairs_with_llm, TOP_K_PAIRS)

            # 1. Granger + granger_sign
            trades = simulate_trades(data, granger_selected, test_start, test_end, threshold, hold, 'granger')
            granger_pnl += sum(t['pnl'] for t in trades)
            granger_trades += len(trades)
            granger_wins += sum(1 for t in trades if t['pnl'] > 0)

            # 2. Granger + inverted sign (sanity check)
            trades = simulate_trades(data, granger_selected, test_start, test_end, threshold, hold, 'granger_inv')
            granger_inv_pnl += sum(t['pnl'] for t in trades)

            # 3. LLM + llm_sign
            trades = simulate_trades(data, llm_selected, test_start, test_end, threshold, hold, 'llm')
            llm_pnl += sum(t['pnl'] for t in trades)
            llm_trades += len(trades)
            llm_wins += sum(1 for t in trades if t['pnl'] > 0)

            # 4. LLM + inverted sign (sanity check)
            trades = simulate_trades(data, llm_selected, test_start, test_end, threshold, hold, 'llm_inv')
            llm_inv_pnl += sum(t['pnl'] for t in trades)

            # 5. Random baseline
            trades = simulate_trades(data, granger_selected, test_start, test_end, threshold, hold, 'random')
            random_pnl += sum(t['pnl'] for t in trades)

        results.append({
            'threshold': threshold,
            'hold_days': hold,
            'granger_pnl': granger_pnl,
            'granger_inv_pnl': granger_inv_pnl,
            'llm_pnl': llm_pnl,
            'llm_inv_pnl': llm_inv_pnl,
            'random_pnl': random_pnl,
            'granger_trades': granger_trades,
            'granger_winrate': granger_wins / granger_trades if granger_trades > 0 else 0,
            'llm_trades': llm_trades,
            'llm_winrate': llm_wins / llm_trades if llm_trades > 0 else 0,
        })

    return pd.DataFrame(results)


def print_results(df: pd.DataFrame):
    """Print results summary."""
    print("\n" + "=" * 70)
    print("BACKTEST RESULTS")
    print("=" * 70)

    # Totals
    total_g = df['granger_pnl'].sum()
    total_gi = df['granger_inv_pnl'].sum()
    total_l = df['llm_pnl'].sum()
    total_li = df['llm_inv_pnl'].sum()
    total_r = df['random_pnl'].sum()

    print("\n[1] TOTAL PnL BY STRATEGY")
    print(f"    {'Strategy':<20} {'PnL':>15}")
    print("    " + "-" * 40)
    print(f"    {'LLM':<20} ${total_l:>+13,.0f}")
    print(f"    {'Granger':<20} ${total_g:>+13,.0f}")
    print(f"    {'Random':<20} ${total_r:>+13,.0f}")
    print(f"    {'LLM (inverted)':<20} ${total_li:>+13,.0f}")
    print(f"    {'Granger (inverted)':<20} ${total_gi:>+13,.0f}")

    # Sanity check
    print("\n[2] SANITY CHECK")
    print(f"    Granger + Granger_inv ≈ 0: ${total_g + total_gi:+,.0f}")
    print(f"    LLM + LLM_inv ≈ 0: ${total_l + total_li:+,.0f}")
    print(f"    Random ≈ 0: ${total_r:+,.0f}")

    if len(df) > 1:
        # By threshold
        print("\n[3] BY THRESHOLD")
        print(f"    {'Thresh':>6} | {'Granger':>12} | {'LLM':>12} | {'LLM Adv':>12}")
        print("    " + "-" * 55)
        for thresh in sorted(df['threshold'].unique()):
            sub = df[df['threshold'] == thresh]
            g = sub['granger_pnl'].sum()
            l = sub['llm_pnl'].sum()
            print(f"    {thresh:>5.0%} | ${g:>+10,.0f} | ${l:>+10,.0f} | ${l-g:>+10,.0f}")

        # By hold
        print("\n[4] BY HOLD PERIOD")
        print(f"    {'Hold':>5} | {'Granger':>12} | {'LLM':>12} | {'LLM Adv':>12}")
        print("    " + "-" * 55)
        for hold in sorted(df['hold_days'].unique()):
            sub = df[df['hold_days'] == hold]
            g = sub['granger_pnl'].sum()
            l = sub['llm_pnl'].sum()
            print(f"    {hold:>4}d | ${g:>+10,.0f} | ${l:>+10,.0f} | ${l-g:>+10,.0f}")

    # Best config
    best = df.loc[df['llm_pnl'].idxmax()]
    print("\n[5] BEST LLM CONFIG")
    print(f"    Threshold: {best['threshold']:.0%}")
    print(f"    Hold: {best['hold_days']} days")
    print(f"    LLM PnL: ${best['llm_pnl']:+,.0f}")
    print(f"    Granger PnL: ${best['granger_pnl']:+,.0f}")
    print(f"    LLM Advantage: ${best['llm_pnl'] - best['granger_pnl']:+,.0f}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true", help="Run full parameter sweep")
    args = parser.parse_args()

    print("=" * 70)
    print("BACKTEST: Granger vs LLM Pair Selection")
    print("=" * 70)

    print("\n[1] Loading data...")
    data = load_timeseries()
    windows = load_granger_windows()
    llm_cache = load_llm_cache()

    print(f"    Markets: {len(data)}")
    print(f"    Windows: {len(windows)}")
    print(f"    LLM cache: {len(llm_cache)} pairs")

    if not windows:
        print("No Granger pairs! Run granger.py first.")
        return

    if not llm_cache:
        print("Warning: No LLM cache. Run llm_evaluate.py first for LLM comparison.")

    print("\n[2] Running backtest...")
    results = run_backtest(data, windows, llm_cache, sweep=args.sweep)

    print_results(results)

    # Save
    results.to_csv(RESULTS_FILE, index=False)
    print(f"\nSaved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
