"""Model parameters, in one place.

Every value here is the one used for the thesis results (delivery year 2025,
Germany). Change a value here, or override it in the notebook before running a
section (e.g. ``config.MIN_UP_HOURS = 4.0``) -- every function reads these at
call time.
"""
from pathlib import Path

# ── Delivery year and paths ─────────────────────────────────────────────────
DELIVERY_YEAR = 2025
ROOT_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
CACHE_DIR   = RESULTS_DIR / "cache"

# Input files (see data/README.md for where each comes from)
POWER_FILE      = "power_spot_prices.csv"          # DA prices, column POWER_PRICE_COL
POWER_PRICE_COL = "DE_B"                           # Germany day-ahead
ID_SUBDIR       = "ID"
ID_FILE_TMPL    = "ID1_DE_{year}.csv"              # 15-min ID1 prices
ID_PRICE_COL    = "DE_ID1_B"
GAS_FILE        = "TTF EU.csv"                     # daily TTF front-month
CARBON_FILE     = "ETS.csv"                        # daily EUA
CSS_SUBDIR      = "CSS Germany Evolution"          # forward clean-spark-spread curves
Q_CSS_FILE      = "DE_Peak_Quarter_CSS.csv"        # quarterly peak CSS contracts
M_CSS_FILE_TMPL = "css_{year}.csv"                 # monthly peak CSS contracts

# ── Clean spark spread convention (futures convention, used everywhere) ─────
# CSS = power - gas / EFFICIENCY - EMISSION_FACTOR * carbon
EFFICIENCY      = 0.50
EMISSION_FACTOR = 0.185
HEAT_RATE       = 1.0 / EFFICIENCY

PEAK_START_HOUR, PEAK_END_HOUR = 8, 20             # EEX Peak (Mon-Fri 08-20)

# ── CCGT (1 MW, unit commitment) ────────────────────────────────────────────
P_CCGT          = 1.0      # MW
MIN_UP_HOURS    = 2.0      # once started, stay committed at least this long
MIN_DOWN_HOURS  = 2.0      # once stopped, stay off at least this long
TURN_ON_HOURS   = 1.0      # ramp-up periods earn no revenue
TURN_OFF_HOURS  = 1.0      # ramp-down periods earn no revenue
START_COST_EUR  = 120.0    # EUR per start

# ── Forward hedging ─────────────────────────────────────────────────────────
Q_CAP_MONTHS = 30          # quarterly contracts: history kept before delivery
M_CAP_MONTHS = 12          # monthly contracts: history kept, and the Q->M roll date
N_TRANCHES   = 12          # Intrinsic (tranche) hedge: one tranche per pre-delivery month
MONTH_TO_Q   = {m: (m - 1) // 3 + 1 for m in range(1, 13)}

# ── BESS (1 MW) ─────────────────────────────────────────────────────────────
P_BESS             = 1.0
DURATIONS          = [1, 2, 4]   # hours -> energy = P_BESS * duration
ETA                = 0.90        # round-trip efficiency (sqrt(ETA) per leg)
SOC_MIN_FRAC       = 0.10
SOC_MAX_FRAC       = 0.90
CYCLES_PER_DAY_CAP = 2.0         # full-equivalent cycles per calendar day

# ── Co-location ─────────────────────────────────────────────────────────────
CONNECTION_CAP = 1.0             # MW, shared grid connection
COUPLING_MODE  = "exclusivity"   # one flow at a time: CCGT, OR BESS charge, OR BESS discharge
                                 # ("net_flow" = idealised net-metering benchmark)

# ── Solver ──────────────────────────────────────────────────────────────────
SOLVER_TIME_LIMIT = 60           # seconds per single-day MILP
SOLVER_MIP_GAP    = 1e-4
N_JOBS            = -1           # parallel workers for the day-by-day MILPs (-1 = all cores, 1 = serial)

# ── Quick test ──────────────────────────────────────────────────────────────
# True: every physical model runs on a short window instead of the full year,
# just to check the pipeline end-to-end. Annual EUR figures are then NOT the
# thesis numbers.
QUICK_TEST       = False
QUICK_TEST_START = f"{DELIVERY_YEAR}-05-12"
QUICK_TEST_DAYS  = 14
