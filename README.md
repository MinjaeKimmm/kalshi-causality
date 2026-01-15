# Kalshi Causality Experiment

Test whether LLM-identified causal relationships between prediction markets outperform purely statistical (Granger causality) pair selection for trading.

## Quick Start

```bash
# Install dependencies
pip install pandas numpy requests aiohttp openai statsmodels tqdm python-dotenv

# Set up OpenAI API key
echo "OPENAI_API_KEY=sk-..." > .env

# Run the pipeline
python fetch_data.py          # 1. Fetch trades from Kalshi (~30 min)
python build_timeseries.py    # 2. Build daily OHLCV (~1 min)
python granger.py             # 3. Compute Granger pairs (~5 min)
python llm_evaluate.py        # 4. LLM evaluation (~10 min, cached)
python backtest.py --sweep    # 5. Run trading simulation
```

## Pipeline

```
Kalshi API → Raw Trades → Daily OHLCV → Granger Pairs → LLM Scores → Backtest
             fetch_data    build_ts      granger.py     llm_eval     backtest
```

## File Structure

```
kalshi_causality/
├── config.py              # All configuration
├── fetch_data.py          # Step 1: Kalshi API → raw trades
├── build_timeseries.py    # Step 2: Raw trades → daily OHLCV
├── granger.py             # Step 3: Compute Granger causality pairs
├── llm_evaluate.py        # Step 4: LLM evaluation of pairs
├── backtest.py            # Step 5: Trading simulation
├── data/
│   ├── trades/            # Raw trade CSVs
│   ├── timeseries/        # Daily OHLCV CSVs
│   └── events.csv         # Ticker → title mapping
└── output/
    ├── granger_pairs.json # Granger results per window
    ├── llm_cache.json     # Cached LLM evaluations
    └── results.csv        # Backtest results
```

## How It Works

### 1. Data Pipeline
- Fetches all Economics category trades from Kalshi
- Converts tick data to daily OHLCV with forward-fill for gaps
- Filters: min 30 day lifespan, 20 trading days, 50 trades

### 2. Granger Analysis
- Rolling windows: 60-day train + 30-day test
- For each pair: test both directions (A→B and B→A)
- Transform to log-odds, difference if non-stationary
- Output: top 100 pairs per window by p-value

### 3. LLM Evaluation
- GPT-4o-mini evaluates each pair for:
  - `has_mechanism`: Is there a real causal mechanism?
  - `strength`: high/medium/low/none
  - `sign`: positive (same direction) or negative (opposite)
- Results cached to avoid repeated API calls

### 4. Backtest
- **Granger strategy**: Top 20 pairs by p-value, correlation-based sign
- **LLM strategy**: Top 20 pairs by LLM score (among has_mechanism=True), LLM sign
- Trading rule: When leader moves > threshold → trade follower
- Five-way comparison with sanity checks (inverted + random)

## Key Parameters (config.py)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `LOOKBACK_DAYS` | 60 | Training window size |
| `FORWARD_DAYS` | 30 | Test window size |
| `N_WINDOWS` | 20 | Number of rolling windows |
| `TOP_N_GRANGER` | 100 | Top pairs to evaluate with LLM |
| `TOP_K_PAIRS` | 20 | Top pairs to trade per window |
| `TX_COST` | 0.0 | Transaction cost (set 0.005 for realistic) |

## Expected Results

With TX_COST=0 (before transaction costs):
- **LLM**: ~+$290K
- **Granger**: ~+$54K
- **Random**: ~$0

Key insight: LLM wins fewer windows (35%) but avoids catastrophic losses (25-40% smaller avg loss per trade).

## Rerunning Parts

```bash
# Just rerun backtest with new params (edit config.py first)
python backtest.py --sweep

# Recompute Granger with more windows
python granger.py --windows 30

# Force re-evaluate all LLM pairs (delete cache first)
rm output/llm_cache.json
python llm_evaluate.py
```
