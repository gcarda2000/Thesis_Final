"""CCGT: unit-commitment dispatch (DA + ID), forward hedging strategies, and the
financial/physical cash-flow decomposition.

Physical value
    Day-ahead (hourly) and intraday (15-min) dispatch are each a day-chunked
    unit-commitment MILP (start costs, minimum up/down time, turn-on/off ramp).
    They are combined with the two-settlement identity

        total = DA revenue + ID-optimal revenue - DA position revalued at ID-CSS

Financial value (pre-delivery, on the stitched forward CSS curve per month)
    Intrinsic (tranche)  -- 12 equal tranches, each locked at the first CSS>0
                            print of its pre-delivery month (skipped if none).
    Rolling Intrinsic    -- lock the full MW when CSS>0, unlock (bank the
                            spread) when CSS<0, re-lock on the next CSS>0.
    Whatever is still locked at delivery settles against the realised peak CSS.
"""
import math

import numpy as np
import pandas as pd
import pulp

from . import config as cfg
from .data import peak_mask
from .solver import make_solver, map_days, day_slices


# ═════════════════════════════════════════════════════════════════════════════
# Unit commitment
# ═════════════════════════════════════════════════════════════════════════════
def uc_periods(dt, min_up=None, min_down=None, turn_on=None, turn_off=None):
    """Convert the UC parameters from hours to periods of length dt."""
    min_up = cfg.MIN_UP_HOURS if min_up is None else min_up
    min_down = cfg.MIN_DOWN_HOURS if min_down is None else min_down
    turn_on = cfg.TURN_ON_HOURS if turn_on is None else turn_on
    turn_off = cfg.TURN_OFF_HOURS if turn_off is None else turn_off
    return (max(1, math.ceil(min_up / dt)), max(1, math.ceil(min_down / dt)),
            max(0, math.ceil(turn_on / dt)), max(0, math.ceil(turn_off / dt)))


def add_uc_block(m, T, min_up_p, min_down_p, turn_on_p, turn_off_p):
    """Add the CCGT unit-commitment variables/constraints to MILP `m`.

    u   committed (binary)
    z,w start / stop indicators (continuous in [0,1]; the start cost drives them to 0/1)
    eff realised output fraction = u minus the ramp-up/ramp-down periods
    """
    u = [pulp.LpVariable(f"u_{t}", cat="Binary") for t in range(T)]
    z = [pulp.LpVariable(f"z_{t}", lowBound=0, upBound=1) for t in range(T)]
    w = [pulp.LpVariable(f"w_{t}", lowBound=0, upBound=1) for t in range(T)]
    eff = [pulp.LpVariable(f"eff_{t}", lowBound=0, upBound=1) for t in range(T)]
    for t in range(T):
        prev_u = u[t - 1] if t > 0 else 0
        m += z[t] >= u[t] - prev_u
        m += w[t] >= prev_u - u[t]
        wl_up = min(min_up_p, T - t)
        if wl_up > 0:
            m += pulp.lpSum(u[t:t + wl_up]) >= wl_up * z[t]
        wl_dn = min(min_down_p, T - t)
        if wl_dn > 0:
            m += pulp.lpSum([1 - u[j] for j in range(t, t + wl_dn)]) >= wl_dn * w[t]
        ramp_up = [z[t - j] for j in range(0, turn_on_p) if t - j >= 0]
        ramp_dn = [w[t + j] for j in range(1, turn_off_p + 1) if t + j < T]
        m += eff[t] == u[t] - (pulp.lpSum(ramp_up) if ramp_up else 0) - (pulp.lpSum(ramp_dn) if ramp_dn else 0)
    return u, z, w, eff


def _solve_uc_day(args):
    css_d, dt, periods, start_cost, p_ccgt, time_limit, gap = args
    T = len(css_d)
    m = pulp.LpProblem("uc_day", pulp.LpMaximize)
    u, z, w, eff = add_uc_block(m, T, *periods)
    m += pulp.lpSum(eff[t] * p_ccgt * float(css_d[t]) * dt for t in range(T)) - start_cost * pulp.lpSum(z)
    m.solve(make_solver(time_limit, gap))
    eff_v = np.array([pulp.value(e) or 0.0 for e in eff])
    u_v = np.array([round(pulp.value(x) or 0.0) for x in u], dtype=float)
    z_v = np.array([pulp.value(x) or 0.0 for x in z])
    return eff_v, u_v, start_cost * z_v


def dispatch_ccgt(css, dt, start_cost=None, n_jobs=None):
    """CCGT-only unit commitment (own connection), solved per calendar day.

    css : Series (hourly DA, dt=1.0, or 15-min ID, dt=0.25) [EUR/MWh]
    Returns DataFrame with columns css, eff (output fraction), u (committed),
    start_cost (EUR, at the period of each start), realized (EUR per period).
    """
    start_cost = cfg.START_COST_EUR if start_cost is None else start_cost
    n_jobs = cfg.N_JOBS if n_jobs is None else n_jobs
    periods = uc_periods(dt)
    vals = css.values.astype(float)
    sl = day_slices(css.index)
    args = [(vals[a:b], dt, periods, start_cost, cfg.P_CCGT, cfg.SOLVER_TIME_LIMIT, cfg.SOLVER_MIP_GAP)
            for a, b in sl]
    out = map_days(_solve_uc_day, args, n_jobs)
    df = pd.DataFrame({"css": vals,
                       "eff": np.concatenate([o[0] for o in out]),
                       "u": np.concatenate([o[1] for o in out]),
                       "start_cost": np.concatenate([o[2] for o in out])}, index=css.index)
    df["realized"] = df["eff"] * cfg.P_CCGT * df["css"] * dt - df["start_cost"]
    df["is_peak"] = peak_mask(df.index)
    df["month"] = df.index.month
    df.attrs["dt"] = dt
    return df


def two_settlement(da, id_):
    """CCGT two-settlement value [EUR] from a DA and an ID dispatch table.

    total = DA revenue + ID revenue - DA position revalued at ID-CSS.
    The DA start costs are sunk, so they are netted out of the revaluation too.
    """
    dt_id = id_.attrs["dt"]
    da_rev = float(da["realized"].sum())
    id_rev = float(id_["realized"].sum())
    da_eff_at_id = da["eff"].reindex(id_.index, method="ffill").values
    da_pos_at_id = float(np.sum(da_eff_at_id * cfg.P_CCGT * id_["css"].values * dt_id)) \
        - float(da["start_cost"].sum())
    return {"da_eur": da_rev, "id_incr_eur": id_rev - da_pos_at_id,
            "total_eur": da_rev + id_rev - da_pos_at_id,
            "starts_da": int(round(da["start_cost"].sum() / max(cfg.START_COST_EUR, 1e-9))),
            "starts_id": int(round(id_["start_cost"].sum() / max(cfg.START_COST_EUR, 1e-9)))}


# ═════════════════════════════════════════════════════════════════════════════
# Hedging strategies on the forward CSS curve
# ═════════════════════════════════════════════════════════════════════════════
def rolling_intrinsic(css):
    """Lock when CSS>0, unlock (bank locked - current) when CSS<0, re-lock on
    the next CSS>0. Returns banked P&L, final lock (NaN if open) and events."""
    locked, hedged = None, False
    banked = 0.0
    events, locked_s = [], pd.Series(np.nan, index=css.index)
    for d, x in css.items():
        if pd.isna(x):
            continue
        if not hedged and x > 0:
            locked, hedged = x, True
            events.append((d, "initial_lock" if not events else "relock", x, 0.0))
        elif hedged and x < 0:
            banked += locked - x
            events.append((d, "unlock", x, locked - x))
            locked, hedged = None, False
        if hedged:
            locked_s[d] = locked
    return {"total_banked": banked, "final_locked": locked if hedged else np.nan,
            "events": pd.DataFrame(events, columns=["date", "type", "css", "pnl"]),
            "locked_series": locked_s}


def intrinsic_tranche(css, delivery_start, n_tranches=None):
    """Tranche k (k-th month before delivery) locks 1/n of the MW at the first
    CSS>0 print in its month; if CSS never turns positive it stays unhedged."""
    n = n_tranches or cfg.N_TRANCHES
    valid = css.dropna()
    locks, events = [], []
    for k in range(n, 0, -1):
        m0 = delivery_start - pd.DateOffset(months=k)
        m1 = delivery_start - pd.DateOffset(months=k - 1)
        pos = valid[(valid.index >= m0) & (valid.index < m1)]
        pos = pos[pos > 0]
        if len(pos):
            locks.append(float(pos.iloc[0]))
            events.append((pos.index[0], "tranche_lock", k, float(pos.iloc[0])))
        else:
            events.append((m0 + (m1 - m0) / 2, "tranche_skip", k, np.nan))
    return {"hedge_frac": len(locks) / n, "avg_lock": float(np.mean(locks)) if locks else np.nan,
            "events": pd.DataFrame(events, columns=["date", "type", "tranche_k", "css"])}


# ═════════════════════════════════════════════════════════════════════════════
# Cash-flow decomposition (EUR/MWh per peak capacity hour, per delivery month)
# ═════════════════════════════════════════════════════════════════════════════
def physical_by_month(da, id_):
    """Per-month physical rates, all expressed per PEAK capacity hour so they
    stack with the financial (peak-contract) leg.

    da_peak / da_offpeak : DA realised revenue (net of start costs)
    id_peak / id_offpeak : ID increment over the DA position revalued at ID-CSS
    css_peak_mean        : mean realised peak CSS (settles the open hedge)
    """
    dt_id = id_.attrs["dt"]
    pk, op = da[da["is_peak"]], da[~da["is_peak"]]
    n_pk = pk.groupby("month").size()
    n_op = op.groupby("month").size()

    da_at_id = (id_.index.floor("h").map(da["eff"]).fillna(0.0).values * id_["css"].values
                - id_.index.floor("h").map(da["start_cost"]).fillna(0.0).values)
    incr = (id_["realized"].values / dt_id) - da_at_id        # EUR/MWh-equivalent rate per interval
    inc = pd.DataFrame({"incr": incr, "is_peak": id_["is_peak"].values, "month": id_["month"].values})

    ratio = n_op / n_pk
    out = pd.DataFrame({
        "n_peak_h": n_pk, "n_offpeak_h": n_op,
        "css_peak_mean": pk.groupby("month")["css"].mean(),
        "da_peak": pk.groupby("month")["realized"].mean(),
        "id_peak": inc[inc.is_peak].groupby("month")["incr"].mean(),
        "da_offpeak": op.groupby("month")["realized"].mean() * ratio,
        "id_offpeak": inc[~inc.is_peak].groupby("month")["incr"].mean() * ratio,
    })
    out["PHYS"] = out[["da_peak", "id_peak", "da_offpeak", "id_offpeak"]].sum(axis=1)
    return out


def strategy_cashflows(phys, stitched, year=None):
    """Monthly FIN/PHYS/TOTAL table for Spot only, Intrinsic and Rolling Intrinsic.

    Returns (monthly: dict of DataFrames, annual: DataFrame in EUR/yr for 1 MW,
    strat_results: per-month strategy outputs for plotting)."""
    year = year or cfg.DELIVERY_YEAR
    monthly, strat = {}, {"Intrinsic": {}, "Rolling Intrinsic": {}}
    rows = {"Spot only": [], "Intrinsic": [], "Rolling Intrinsic": []}
    for m in phys.index:
        pm = phys.loc[m, "css_peak_mean"]
        t = intrinsic_tranche(stitched[m], pd.Timestamp(f"{year}-{m:02d}-01"))
        r = rolling_intrinsic(stitched[m])
        strat["Intrinsic"][m], strat["Rolling Intrinsic"][m] = t, r
        lbar = 0.0 if np.isnan(t["avg_lock"]) else t["avg_lock"]
        fin_t_settle = t["hedge_frac"] * (lbar - pm)
        fin_r_settle = (r["final_locked"] - pm) if not np.isnan(r["final_locked"]) else 0.0
        for name, settle, extr in [("Spot only", 0.0, 0.0),
                                   ("Intrinsic", fin_t_settle, 0.0),
                                   ("Rolling Intrinsic", fin_r_settle, r["total_banked"])]:
            rows[name].append({"month": m, "FIN_settlement": settle, "FIN_rolling": extr,
                               "FIN": settle + extr, "PHYS": phys.loc[m, "PHYS"],
                               "TOTAL": settle + extr + phys.loc[m, "PHYS"]})
    n_pk = phys["n_peak_h"]
    annual = {}
    for name, rr in rows.items():
        df = pd.DataFrame(rr).set_index("month")
        monthly[name] = df
        # EUR/yr = sum over months of (rate x that month's peak hours)
        annual[name] = {c: float((df[c] * n_pk).sum()) for c in ["FIN_settlement", "FIN_rolling", "FIN", "PHYS", "TOTAL"]}
    annual = pd.DataFrame(annual).T
    annual["DA_phys"] = float(((phys["da_peak"] + phys["da_offpeak"]) * n_pk).sum())
    annual["ID_phys"] = float(((phys["id_peak"] + phys["id_offpeak"]) * n_pk).sum())
    return monthly, annual, strat
