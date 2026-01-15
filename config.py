"""
Configuration for Kalshi Causality Experiment.
All paths and parameters in one place.
"""
from pathlib import Path

# =============================================================================
# Paths
# =============================================================================
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
TRADES_DIR = DATA_DIR / "trades"
TIMESERIES_DIR = DATA_DIR / "timeseries"
EVENTS_FILE = DATA_DIR / "events.csv"

OUTPUT_DIR = ROOT / "output"
GRANGER_FILE = OUTPUT_DIR / "granger_pairs.json"
LLM_CACHE_FILE = OUTPUT_DIR / "llm_cache.json"
RESULTS_FILE = OUTPUT_DIR / "results.csv"

# Create directories
for d in [TRADES_DIR, TIMESERIES_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Data Fetching
# =============================================================================
KALSHI_API_URL = "https://api.elections.kalshi.com/trade-api/v2"
FETCH_CATEGORY = "Economics"  # Which category to fetch
MIN_TRADES = 30               # Minimum trades to save a market
MAX_CONCURRENT = 10           # Parallel API requests

# =============================================================================
# Timeseries Building
# =============================================================================
MIN_LIFESPAN_DAYS = 30   # Minimum days from first to last trade
MIN_UNIQUE_DAYS = 20     # Minimum unique trading days
MIN_TOTAL_TRADES = 50    # Minimum total trades

# =============================================================================
# Granger Analysis
# =============================================================================
LOOKBACK_DAYS = 60       # Training window size
FORWARD_DAYS = 30        # Test window size
MIN_OVERLAP = 30         # Minimum overlapping observations
MAX_LAG = 5              # Maximum lag for Granger test
N_WINDOWS = 20           # Number of rolling windows
TOP_N_GRANGER = 100      # Top N pairs by p-value to evaluate

# =============================================================================
# LLM Evaluation
# =============================================================================
LLM_MODEL = "gpt-5-nano"
LLM_MAX_CONCURRENT = 10
STRENGTH_WEIGHTS = {"high": 1.0, "medium": 0.6, "low": 0.3, "none": 0.0}

# =============================================================================
# Backtesting
# =============================================================================
TOP_K_PAIRS = 20         # Top K pairs to trade per window
POSITION_SIZE = 100      # $ per contract point
TX_COST = 0.0            # Transaction cost (0 for analysis, 0.005 for realistic)

# Parameter sweep
THRESHOLDS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10]
HOLD_DAYS = [1, 3, 5, 7, 10, 14, 21]
