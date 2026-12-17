# Co-locating a CCGT and a battery: market value in Germany

Code for the master thesis. It values three assets on the German market for
delivery year 2025, each with 1 MW capacity:

1. **CCGT**: unit-commitment dispatch against day-ahead and intraday clean spark
   spreads, plus two forward hedging strategies on the peak CSS curve
   (Intrinsic tranche and Rolling Intrinsic).
2. **BESS** (1, 2 and 4 h): day-ahead arbitrage with intraday re-optimisation.
3. **Co-location**: CCGT and BESS behind one 1 MW grid connection, optimised jointly.
4. **Stochastic analysis**: 400 Sobol market scenarios (solar duck curve, forward
   CSS level, CSS volatility, DA–ID spread) to test whether the co-location premium holds.

Everything is in one notebook, **`thesis_main.ipynb`**, which runs the main
optimisations and draws the main figures. The model code is in the `thesis/` package:

| Module | Content |
|---|---|
| `config.py` | every model parameter, in one place |
| `data.py` | loading prices, building the clean spark spread, stitching the forward curves |
| `ccgt.py` | CCGT unit-commitment MILP, two-settlement (DA + ID), hedging strategies |
| `bess.py` | BESS arbitrage MILP and two-settlement |
| `colocation.py` | joint CCGT + BESS MILP on a shared connection |
| `stochastic.py` | scenario shocks, Sobol sampling, Monte Carlo, risk metrics, sensitivity |
| `plots.py`, `palette.py` | figures and colours |
| `solver.py`, `cache.py` | HiGHS/CBC set-up, per-day parallel solving, result cache |

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab thesis_main.ipynb
```

1. Put the market data in `data/` as described in [`data/README.md`](data/README.md).
   The data is licensed and not included.
2. Run all cells. The first run solves one small MILP per day and asset and takes
   roughly 30–60 minutes on a laptop. Results are cached in `results/cache/`; set `RECOMPUTE = True`
   to re-solve.
3. `QUICK_TEST = True` runs everything on a two-week window, to check the setup.
4. The Monte Carlo (400 scenarios × a full year of MILPs) takes days, so the notebook
   loads the saved run in `results/stochastic_results_400.csv` by default. Set
   `RUN_MONTE_CARLO = True` to re-run it (it also needs `css_2024.csv`).

## Main modelling choices

* Clean spark spread in the futures convention: `power − gas/0.50 − 0.185·carbon`.
* CCGT: binary commitment, 2 h minimum up/down time, 1 h ramp-up and ramp-down with no
  revenue, 120 EUR per start. Solved per calendar day.
* Two-settlement: the day-ahead schedule is fixed, then the asset re-optimises against
  intraday prices and the DA position is bought back at intraday prices.
* BESS: 90 % round-trip efficiency, SOC 10–90 %, at most 2 full cycles per day, SOC
  reset every day.
* Co-location: one joint MILP per day; the CCGT and the battery cannot export at the
  same time (exclusivity on the 1 MW connection).
