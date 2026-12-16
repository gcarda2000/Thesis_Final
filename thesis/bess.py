"""BESS: perfect-foresight arbitrage MILP and the DA + ID two-settlement.

Per calendar day (exact: the SOC resets to SOC_MIN at every midnight and the
cycle cap is per day, so days are independent):

    max  sum_t price_t * (dis_t - ch_t) * dt
    s.t. soc_{t+1} = soc_t + sqrt(eta) * ch_t * dt - dis_t * dt / sqrt(eta)
         SOC_MIN*E <= soc_t <= SOC_MAX*E,   soc_0 = soc_T = SOC_MIN*E
         ch_t <= P * mode_t,  dis_t <= P * (1 - mode_t)      (mode binary: no simultaneous ch/dis)
         sum_t ch_t * dt <= CYCLES_PER_DAY_CAP * E
"""
import numpy as np
import pandas as pd
import pulp

from . import config as cfg
from .solver import make_solver, map_days, day_slices


def _solve_bess_day(args):
    prices_d, dt, power_mw, energy, eta, soc_min_f, soc_max_f, cap, time_limit, gap = args
    T = len(prices_d)
    eta_sqrt = np.sqrt(eta)
    soc_min, soc_max = soc_min_f * energy, soc_max_f * energy
    m = pulp.LpProblem("bess_day", pulp.LpMaximize)
    ch = [pulp.LpVariable(f"ch_{t}", lowBound=0, upBound=power_mw) for t in range(T)]
    dis = [pulp.LpVariable(f"dis_{t}", lowBound=0, upBound=power_mw) for t in range(T)]
    mode = [pulp.LpVariable(f"mode_{t}", cat="Binary") for t in range(T)]
    soc = [pulp.LpVariable(f"soc_{t}", lowBound=soc_min, upBound=soc_max) for t in range(T + 1)]
    m += soc[0] == soc_min
    for t in range(T):
        m += soc[t + 1] == soc[t] + eta_sqrt * ch[t] * dt - dis[t] * dt / eta_sqrt
        m += ch[t] <= power_mw * mode[t]
        m += dis[t] <= power_mw * (1 - mode[t])
    m += soc[T] == soc[0]
    m += pulp.lpSum(ch[t] * dt for t in range(T)) <= cap
    m += pulp.lpSum((dis[t] - ch[t]) * float(prices_d[t]) * dt for t in range(T))
    m.solve(make_solver(time_limit, gap))
    return (np.array([v.value() or 0.0 for v in ch]), np.array([v.value() or 0.0 for v in dis]))


def optimize_bess(prices, dt, duration_h, eta=None, n_jobs=None):
    """Standalone BESS on its own connection. prices: Series [EUR/MWh].

    Returns (revenue_eur, schedule DataFrame with charge/discharge [MW])."""
    eta = cfg.ETA if eta is None else eta
    n_jobs = cfg.N_JOBS if n_jobs is None else n_jobs
    energy = cfg.P_BESS * duration_h
    vals = prices.values.astype(float)
    args = [(vals[a:b], dt, cfg.P_BESS, energy, eta, cfg.SOC_MIN_FRAC, cfg.SOC_MAX_FRAC,
             cfg.CYCLES_PER_DAY_CAP * energy, cfg.SOLVER_TIME_LIMIT, cfg.SOLVER_MIP_GAP)
            for a, b in day_slices(prices.index)]
    out = map_days(_solve_bess_day, args, n_jobs)
    sched = pd.DataFrame({"charge": np.concatenate([o[0] for o in out]),
                          "discharge": np.concatenate([o[1] for o in out])}, index=prices.index)
    revenue = float(np.sum((sched["discharge"] - sched["charge"]).values * vals * dt))
    return revenue, sched


def two_settlement(da_rev, da_sched, id_rev, id_prices, dt_id):
    """total = DA revenue + ID-optimal revenue - DA position revalued at ID prices
    (the DA hourly position is held flat across the four 15-min ID intervals)."""
    da_net = (da_sched["discharge"] - da_sched["charge"]).reindex(id_prices.index, method="ffill").values
    da_pos_at_id = float(np.sum(da_net * id_prices.values * dt_id))
    return {"da_eur": da_rev, "id_incr_eur": id_rev - da_pos_at_id,
            "total_eur": da_rev + id_rev - da_pos_at_id}


def run_bess(da_prices, id_prices, durations=None, eta=None, n_jobs=None):
    """DA and ID optimisation + settlement for each duration.

    Returns (summary DataFrame, {duration: {"da": sched, "id": sched}})."""
    durations = durations or cfg.DURATIONS
    dt_id = (id_prices.index[1] - id_prices.index[0]).total_seconds() / 3600
    rows, scheds = [], {}
    for D in durations:
        da_rev, da_s = optimize_bess(da_prices, 1.0, D, eta, n_jobs)
        id_rev, id_s = optimize_bess(id_prices, dt_id, D, eta, n_jobs)
        st = two_settlement(da_rev, da_s, id_rev, id_prices, dt_id)
        rows.append({"duration_h": D, "energy_mwh": cfg.P_BESS * D, **st,
                     "cycles_da": float(da_s["charge"].sum() * 1.0 / (cfg.P_BESS * D))})
        scheds[D] = {"da": da_s, "id": id_s}
        print(f"  BESS {D}h: DA EUR {st['da_eur']:>9,.0f} | ID incr EUR {st['id_incr_eur']:>9,.0f} "
              f"| total EUR {st['total_eur']:>9,.0f}")
    return pd.DataFrame(rows).set_index("duration_h"), scheds
