"""Stochastic analysis: Monte Carlo over four market shocks applied to the real
2025 data, re-solving the CCGT, BESS (4h) and co-location (4h) models per scenario.

Shock parameters (each sampled on its range with a scrambled Sobol design):
  duck_curve_scale  [0, 1]  May-Oct: each day's 3 most expensive hours cut by up to 35%,
                            6 cheapest hours lifted by up to 20% (DA, propagated to ID).
  css_fwd_scale    [-1, 0]  Forward CSS hedge curves scaled toward zero by up to
                            CSS_CHANGE_MAX_SCALE (the realised 2024->2025 change in the
                            stitched curve's std). CCGT/co-location only.
  css_da_vol_scale [-1, 1]  DA and ID CSS widened/narrowed around each day's own mean
                            by up to 20%. CCGT/co-location only.
  da_id_vol_scale  [-1, 1]  DA and ID power prices widened/narrowed around each day's
                            own mean by up to 40%, year-round. Affects all assets.

The financial leg (Rolling Intrinsic) is added to both the standalone CCGT and the
co-located site, since it belongs to the CCGT asset whatever shares its connection.
"""
import time

import numpy as np
import pandas as pd

from . import bess, ccgt, colocation
from . import config as cfg
from .data import build_css, load_da_power, load_forward_curves, load_gas_carbon_daily, load_id_prices, peak_mask

# ── Shock magnitudes ─────────────────────────────────────────────────────────
DUCK_CURVE_MONTHS = [5, 6, 7, 8, 9, 10]
DUCK_TOP_N, DUCK_BOTTOM_N = 3, 6
DUCK_MAX_TOP_REDUCTION = 0.35
DUCK_MAX_BOTTOM_INCREASE = 0.20
DA_ID_VOL_MAX_SCALE = 0.40
CSS_DA_VOL_MAX_SCALE = 0.20     # stated stress assumption (the empirical 2024->2025 move is ~4%)
BESS_DURATION_H = 4

PARAM_SPECS = {
    "duck_curve_scale": dict(range=(0.0, 1.0), label="Duck-curve flattening"),
    "css_fwd_scale":    dict(range=(-1.0, 0.0), label="Forward CSS flattening"),
    "css_da_vol_scale": dict(range=(-1.0, 1.0), label="DA/ID CSS volatility"),
    "da_id_vol_scale":  dict(range=(-1.0, 1.0), label="ID-DA spread"),
}
PARAM_NAMES = list(PARAM_SPECS)
N_MC_SCENARIOS = 400
RANDOM_SEED = 123


# ── Shock transforms ─────────────────────────────────────────────────────────
def apply_duck_curve(power, top_reduction, bottom_increase):
    """Per day in DUCK_CURVE_MONTHS: top-N hours reduced, bottom-N hours raised
    (by a fraction of |price|). Returns (shocked, additive delta)."""
    s = power.copy()
    delta = pd.Series(0.0, index=s.index)
    if top_reduction == 0.0 and bottom_increase == 0.0:
        return s, delta
    in_season = s.index.month.isin(DUCK_CURVE_MONTHS)
    if not in_season.any():
        return s, delta
    sub = s[in_season]
    by_day = sub.groupby(sub.index.normalize())
    rank = by_day.rank(method="first", ascending=False)
    n_in_day = by_day.transform("size")
    top_idx = sub.index[(rank <= DUCK_TOP_N).values]
    bot_idx = sub.index[((rank > n_in_day - DUCK_BOTTOM_N) & ~(rank <= DUCK_TOP_N)).values]
    new_top = s.loc[top_idx] - s.loc[top_idx].abs() * top_reduction
    new_bot = s.loc[bot_idx] + s.loc[bot_idx].abs() * bottom_increase
    delta.loc[top_idx] = new_top - s.loc[top_idx]
    delta.loc[bot_idx] = new_bot - s.loc[bot_idx]
    s.loc[top_idx], s.loc[bot_idx] = new_top, new_bot
    return s, delta


def apply_vol_scale(series, scale):
    """Widen (scale>0) or narrow (scale<0) each value's deviation from its own
    daily mean. Returns (shocked, additive delta)."""
    if scale == 0.0:
        return series.copy(), pd.Series(0.0, index=series.index)
    daily_mean = series.groupby(series.index.normalize()).transform("mean")
    delta = (series - daily_mean) * scale
    return series + delta, delta


def propagate_to_id(id_price, delta_hourly):
    """Add the same per-DA-hour delta to every 15-min ID interval in that hour."""
    return id_price + np.asarray(id_price.index.floor("h").map(delta_hourly).fillna(0.0))


# ── Base data and calibration ────────────────────────────────────────────────
def prepare_base(year=None):
    """Load the unshocked inputs once and calibrate CSS_CHANGE_MAX_SCALE."""
    year = year or cfg.DELIVERY_YEAR
    gas_d, carbon_d = load_gas_carbon_daily(year)
    _, _, stitched = load_forward_curves(year)
    _, _, stitched_prev = load_forward_curves(year - 1)
    std_this = pd.concat(list(stitched.values())).std()
    std_prev = pd.concat(list(stitched_prev.values())).std()
    return {"power": load_da_power(year), "id_price": load_id_prices(year),
            "gas_d": gas_d, "carbon_d": carbon_d, "stitched": stitched,
            "css_change_max_scale": float(abs(1.0 - std_this / std_prev))}


def apply_shocks(p, base):
    power_d, d_duck = apply_duck_curve(base["power"], DUCK_MAX_TOP_REDUCTION * p["duck_curve_scale"],
                                       DUCK_MAX_BOTTOM_INCREASE * p["duck_curve_scale"])
    power_s, d_vol = apply_vol_scale(power_d, DA_ID_VOL_MAX_SCALE * p["da_id_vol_scale"])
    id_s = propagate_to_id(base["id_price"], d_duck + d_vol)
    css_vol = CSS_DA_VOL_MAX_SCALE * p["css_da_vol_scale"]
    css_da, _ = apply_vol_scale(build_css(power_s, base["gas_d"], base["carbon_d"]), css_vol)
    css_id, _ = apply_vol_scale(build_css(id_s, base["gas_d"], base["carbon_d"]), css_vol)
    fwd_scale = base["css_change_max_scale"] * p["css_fwd_scale"]
    fwd = {m: s * (1.0 + fwd_scale) for m, s in base["stitched"].items()}
    return {"power": power_s, "id_price": id_s, "css_da": css_da, "css_id": css_id, "fwd": fwd}


# ── One scenario ─────────────────────────────────────────────────────────────
def ccgt_fin_leg(css_da, fwd):
    """Rolling Intrinsic financial P&L [EUR/yr, 1 MW] on the (shocked) forward curves.

    Kept identical to the run that produced results/stochastic_results_400.pkl:
    the 12 monthly EUR/MWh rates are averaged unweighted, then x the year's peak
    hours (the deterministic CCGT section weights by each month's peak hours;
    the difference is ~0.2%)."""
    pk = css_da[peak_mask(css_da.index)]
    pm = pk.groupby(pk.index.month).mean()
    fin = []
    for m in pm.index:
        r = ccgt.rolling_intrinsic(fwd[m])
        settle = (r["final_locked"] - pm[m]) if not np.isnan(r["final_locked"]) else 0.0
        fin.append(settle + r["total_banked"])
    return float(np.mean(fin)) * len(pk)


def run_scenario(p, base, n_jobs=None):
    t0 = time.time()
    s = apply_shocks(p, base)
    dt_id = (s["id_price"].index[1] - s["id_price"].index[0]).total_seconds() / 3600

    da = ccgt.dispatch_ccgt(s["css_da"], 1.0, n_jobs=n_jobs)
    id_ = ccgt.dispatch_ccgt(s["css_id"], dt_id, n_jobs=n_jobs)
    ccgt_only = ccgt.two_settlement(da, id_)["total_eur"]

    b_da_rev, b_da = bess.optimize_bess(s["power"], 1.0, BESS_DURATION_H, n_jobs=n_jobs)
    b_id_rev, _ = bess.optimize_bess(s["id_price"], dt_id, BESS_DURATION_H, n_jobs=n_jobs)
    b = bess.two_settlement(b_da_rev, b_da, b_id_rev, s["id_price"], dt_id)

    j_da = colocation.optimize_joint(s["css_da"], s["power"], 1.0, BESS_DURATION_H, n_jobs=n_jobs)
    j_id = colocation.optimize_joint(s["css_id"], s["id_price"], dt_id, BESS_DURATION_H, n_jobs=n_jobs)
    j = colocation.settle_joint(j_da, j_id)

    return {"BESS_da_eur": b["da_eur"], "BESS_id_incr_eur": b["id_incr_eur"], "BESS_total_eur": b["total_eur"],
            "Coloc_ccgt_total_eur": j["joint_ccgt_total_eur"], "Coloc_bess_total_eur": j["joint_bess_total_eur"],
            "Coloc_total_eur": j["joint_total_eur"], "CCGT_only_total_eur": ccgt_only,
            "CCGT_fin_eur": ccgt_fin_leg(s["css_da"], s["fwd"]),
            "window_hours": float(len(s["css_da"])), "solve_time_s": time.time() - t0}


# ── Scenario design and runner ───────────────────────────────────────────────
def build_scenarios(n=N_MC_SCENARIOS, seed=RANDOM_SEED):
    """Baseline (all shocks 0) + n scrambled-Sobol Monte Carlo scenarios."""
    import warnings
    from scipy.stats import qmc
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # n=400 is not a power of 2 -- kept to match the thesis run
        u = qmc.Sobol(d=len(PARAM_NAMES), scramble=True, seed=seed).random(n)
    lo = np.array([PARAM_SPECS[k]["range"][0] for k in PARAM_NAMES])
    hi = np.array([PARAM_SPECS[k]["range"][1] for k in PARAM_NAMES])
    pts = lo + u * (hi - lo)
    scen = [("baseline", {k: 0.0 for k in PARAM_NAMES})]
    scen += [(f"mc_{i+1}", dict(zip(PARAM_NAMES, map(float, row)))) for i, row in enumerate(pts)]
    return scen


def run_monte_carlo(base, scenarios, n_jobs=None, save_to=None):
    rows, t0 = [], time.time()
    for i, (label, p) in enumerate(scenarios):
        res = run_scenario(p, base, n_jobs=n_jobs)
        rows.append({"scenario": label, **p, **res})
        print(f"  [{i+1}/{len(scenarios)}] {label:10s} {res['solve_time_s']:6.0f}s "
              f"(elapsed {time.time()-t0:,.0f}s)")
        if save_to is not None and (i + 1) % 10 == 0:
            pd.DataFrame(rows).to_pickle(save_to)
    df = pd.DataFrame(rows)
    if save_to is not None:
        df.to_pickle(save_to)
    return df


# ── Results ──────────────────────────────────────────────────────────────────
ASSETS = {"CCGT_standalone_eur": "CCGT", "BESS_standalone_eur": "BESS", "Coloc_eur": "Co-location"}


def derive_metrics(results):
    """Comparable per-asset totals (EUR/MW/yr) and the paired co-location premium.

    Always rebuilt from the raw columns: the saved results file was patched after
    a BESS fix, so any pre-computed summary columns in it may be stale."""
    df = results.copy()
    df["CCGT_standalone_eur"] = df["CCGT_only_total_eur"] + df["CCGT_fin_eur"]
    df["BESS_standalone_eur"] = df["BESS_total_eur"]
    df["Coloc_eur"] = df["Coloc_total_eur"] + df["CCGT_fin_eur"]
    annualise = 8760.0 / df["window_hours"]
    for c in ASSETS:
        df[c + "_per_mw_yr"] = df[c] * annualise
    df["best_standalone_eur"] = np.maximum(df["CCGT_standalone_eur"], df["BESS_standalone_eur"])
    df["premium_eur"] = df["Coloc_eur"] - df["best_standalone_eur"]
    df["premium_per_mw_yr"] = df["premium_eur"] * annualise
    base = df[df["scenario"] == "baseline"].iloc[0]
    mc = df[df["scenario"].str.startswith("mc_")].copy()
    return base, mc


def risk_table(mc):
    rows = []
    cols = [(c + "_per_mw_yr", lbl) for c, lbl in ASSETS.items()] + [("premium_per_mw_yr", "Co-location premium")]
    for col, lbl in cols:
        x = mc[col].values
        p5 = np.percentile(x, 5)
        rows.append({"metric": lbl, "mean": x.mean(), "std": x.std(ddof=1), "P5": p5,
                     "P50": np.median(x), "P95": np.percentile(x, 95),
                     "CVaR5": x[x <= p5].mean(), "P(>0)": float((x > 0).mean())})
    return pd.DataFrame(rows).set_index("metric")


def sensitivity(mc, target):
    """Standardised linear-regression coefficients of `target` on the 4 shock
    parameters (SD of outcome per SD of driver) and the regression R^2."""
    X = mc[PARAM_NAMES].values.astype(float)
    y = mc[target].values.astype(float)
    Xs = (X - X.mean(0)) / X.std(0)
    ys = (y - y.mean()) / y.std()
    A = np.column_stack([np.ones(len(ys)), Xs])
    beta, *_ = np.linalg.lstsq(A, ys, rcond=None)
    r2 = 1 - (ys - A @ beta).var() / ys.var()
    coef = pd.Series(beta[1:], index=[PARAM_SPECS[k]["label"] for k in PARAM_NAMES])
    return coef.sort_values(key=np.abs), float(r2)
