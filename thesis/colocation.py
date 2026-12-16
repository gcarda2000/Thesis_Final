"""Co-location: CCGT and BESS sharing one 1 MW grid connection, jointly
co-optimised in a single MILP per day ("fair joint co-optimisation").

The CCGT keeps exactly the same unit-commitment constraints and start costs as
the CCGT-only benchmark; the only thing that changes is who gets the connection
in each period:

    max  sum_t [ eff_t * P_ccgt * css_t + price_t * (dis_t - ch_t) ] * dt - start_cost * sum_t z_t
    s.t. CCGT unit-commitment block (see ccgt.add_uc_block)
         BESS SOC block (see bess.py), with binaries m_dis, m_ch, m_dis + m_ch <= 1
         coupling, exclusivity (default):  u_t + m_dis_t + m_ch_t <= 1
                   net_flow (benchmark):   |P_ccgt * eff_t + dis_t - ch_t| <= CONNECTION_CAP

Both legs are then settled with their own two-settlement identity, each
revalued against its OWN joint DA schedule.
"""
import numpy as np
import pandas as pd
import pulp

from . import config as cfg
from .ccgt import add_uc_block, uc_periods
from .solver import make_solver, map_days, day_slices


def _solve_joint_day(args):
    (css_d, price_d, dt, power_mw, energy, eta, soc_min_f, soc_max_f, cap, p_ccgt,
     periods, start_cost, coupling, conn_cap, time_limit, gap) = args
    T = len(css_d)
    eta_sqrt = np.sqrt(eta)
    soc_min, soc_max = soc_min_f * energy, soc_max_f * energy
    m = pulp.LpProblem("joint_day", pulp.LpMaximize)

    dis = [pulp.LpVariable(f"dis_{t}", lowBound=0, upBound=power_mw) for t in range(T)]
    ch = [pulp.LpVariable(f"ch_{t}", lowBound=0, upBound=power_mw) for t in range(T)]
    m_dis = [pulp.LpVariable(f"md_{t}", cat="Binary") for t in range(T)]
    m_ch = [pulp.LpVariable(f"mc_{t}", cat="Binary") for t in range(T)]
    soc = [pulp.LpVariable(f"soc_{t}", lowBound=soc_min, upBound=soc_max) for t in range(T + 1)]
    u, z, w, eff = add_uc_block(m, T, *periods)

    m += soc[0] == soc_min
    for t in range(T):
        m += soc[t + 1] == soc[t] + eta_sqrt * ch[t] * dt - dis[t] * dt / eta_sqrt
        m += dis[t] <= power_mw * m_dis[t]
        m += ch[t] <= power_mw * m_ch[t]
        m += m_dis[t] + m_ch[t] <= 1
        if coupling == "exclusivity":
            m += u[t] + m_dis[t] + m_ch[t] <= 1
        else:
            m += p_ccgt * eff[t] + dis[t] - ch[t] <= conn_cap
            m += ch[t] - dis[t] - p_ccgt * eff[t] <= conn_cap
    m += soc[T] == soc[0]
    m += pulp.lpSum(ch[t] * dt for t in range(T)) <= cap
    m += (pulp.lpSum(eff[t] * p_ccgt * float(css_d[t]) * dt + float(price_d[t]) * (dis[t] - ch[t]) * dt
                     for t in range(T)) - start_cost * pulp.lpSum(z))
    m.solve(make_solver(time_limit, gap))

    eff_v = np.array([pulp.value(e) or 0.0 for e in eff])
    u_v = np.array([round(pulp.value(x) or 0.0) for x in u], dtype=float)
    z_v = np.array([pulp.value(x) or 0.0 for x in z])
    return (eff_v, u_v, start_cost * z_v,
            np.array([v.value() or 0.0 for v in ch]), np.array([v.value() or 0.0 for v in dis]))


def optimize_joint(css, prices, dt, duration_h, coupling=None, n_jobs=None):
    """Joint CCGT + BESS dispatch on the shared connection, per calendar day.

    Returns a DataFrame: css, price, ccgt_eff, ccgt_u, ccgt_start_cost, charge, discharge."""
    coupling = coupling or cfg.COUPLING_MODE
    n_jobs = cfg.N_JOBS if n_jobs is None else n_jobs
    energy = cfg.P_BESS * duration_h
    c, p = css.values.astype(float), prices.values.astype(float)
    periods = uc_periods(dt)
    args = [(c[a:b], p[a:b], dt, cfg.P_BESS, energy, cfg.ETA, cfg.SOC_MIN_FRAC, cfg.SOC_MAX_FRAC,
             cfg.CYCLES_PER_DAY_CAP * energy, cfg.P_CCGT, periods, cfg.START_COST_EUR,
             coupling, cfg.CONNECTION_CAP, cfg.SOLVER_TIME_LIMIT, cfg.SOLVER_MIP_GAP)
            for a, b in day_slices(css.index)]
    out = map_days(_solve_joint_day, args, n_jobs)
    df = pd.DataFrame({"css": c, "price": p,
                       "ccgt_eff": np.concatenate([o[0] for o in out]),
                       "ccgt_u": np.concatenate([o[1] for o in out]),
                       "ccgt_start_cost": np.concatenate([o[2] for o in out]),
                       "charge": np.concatenate([o[3] for o in out]),
                       "discharge": np.concatenate([o[4] for o in out])}, index=css.index)
    df.attrs["dt"] = dt
    return df


def _leg_revenues(j):
    dt = j.attrs["dt"]
    ccgt = float(np.sum(j["ccgt_eff"] * cfg.P_CCGT * j["css"] * dt)) - float(j["ccgt_start_cost"].sum())
    bess = float(np.sum((j["discharge"] - j["charge"]) * j["price"] * dt))
    return ccgt, bess


def settle_joint(j_da, j_id):
    """Two-settlement per leg, each against its own joint DA schedule."""
    dt_id = j_id.attrs["dt"]
    ccgt_da, bess_da = _leg_revenues(j_da)
    ccgt_id, bess_id = _leg_revenues(j_id)
    eff_bc = j_da["ccgt_eff"].reindex(j_id.index, method="ffill").values
    ccgt_pos = float(np.sum(eff_bc * cfg.P_CCGT * j_id["css"].values * dt_id)) - float(j_da["ccgt_start_cost"].sum())
    net_bc = (j_da["discharge"] - j_da["charge"]).reindex(j_id.index, method="ffill").values
    bess_pos = float(np.sum(net_bc * j_id["price"].values * dt_id))
    ccgt_total = ccgt_da + ccgt_id - ccgt_pos
    bess_total = bess_da + bess_id - bess_pos
    return {"joint_ccgt_da_eur": ccgt_da, "joint_ccgt_id_incr_eur": ccgt_id - ccgt_pos,
            "joint_ccgt_total_eur": ccgt_total,
            "joint_bess_da_eur": bess_da, "joint_bess_id_incr_eur": bess_id - bess_pos,
            "joint_bess_total_eur": bess_total,
            "joint_total_eur": ccgt_total + bess_total}


def run_colocation(css_da, da_prices, css_id, id_prices, ccgt_only_total, bess_summary,
                   durations=None, n_jobs=None):
    """Joint DA + ID solve per duration, settlement, and comparison against the
    two standalone benchmarks (CCGT-only and BESS on its own connection).

    Returns (summary DataFrame indexed by duration, {duration: {"da": df, "id": df}})."""
    durations = durations or cfg.DURATIONS
    dt_id = (id_prices.index[1] - id_prices.index[0]).total_seconds() / 3600
    rows, scheds = [], {}
    for D in durations:
        j_da = optimize_joint(css_da, da_prices, 1.0, D, n_jobs=n_jobs)
        j_id = optimize_joint(css_id, id_prices, dt_id, D, n_jobs=n_jobs)
        r = settle_joint(j_da, j_id)
        r["duration_h"] = D
        r["ccgt_only_total_eur"] = ccgt_only_total
        r["bess_standalone_total_eur"] = bess_summary.loc[D, "total_eur"]
        r["sum_of_parts_eur"] = ccgt_only_total + r["bess_standalone_total_eur"]
        r["efficiency_pct"] = 100 * r["joint_total_eur"] / r["sum_of_parts_eur"]
        rows.append(r)
        scheds[D] = {"da": j_da, "id": j_id}
        print(f"  Co-location {D}h: joint EUR {r['joint_total_eur']:>9,.0f} "
              f"(CCGT {r['joint_ccgt_total_eur']:,.0f} + BESS {r['joint_bess_total_eur']:,.0f}) "
              f"= {r['efficiency_pct']:.1f}% of sum-of-parts EUR {r['sum_of_parts_eur']:,.0f}")
    return pd.DataFrame(rows).set_index("duration_h"), scheds


def sanity_checks(summary, scheds, bess_summary, ccgt_id_incr, tol=1.0):
    """Structural properties that must hold; prints PASS/FAIL for each."""
    checks = []
    for D, s in scheds.items():
        for stage in ("da", "id"):
            j = s[stage]
            both = ((j["charge"] > 1e-6) & (j["discharge"] > 1e-6)).sum()
            checks.append((f"{D}h {stage.upper()}: no simultaneous charge/discharge", both == 0))
            if cfg.COUPLING_MODE == "exclusivity":
                clash = ((j["ccgt_u"] > 0.5) & ((j["charge"] > 1e-3) | (j["discharge"] > 1e-3))).sum()
                checks.append((f"{D}h {stage.upper()}: one flow at a time on the connection", clash == 0))
    for D, r in summary.iterrows():
        checks.append((f"{D}h: joint ID increment >= 0",
                       r["joint_ccgt_id_incr_eur"] + r["joint_bess_id_incr_eur"] >= -tol))
        checks.append((f"{D}h: joint <= sum of standalone parts", r["joint_total_eur"] <= r["sum_of_parts_eur"] + tol))
        checks.append((f"{D}h: joint CCGT leg <= CCGT-only benchmark",
                       r["joint_ccgt_total_eur"] <= r["ccgt_only_total_eur"] + tol))
        checks.append((f"{D}h: standalone BESS ID increment >= 0", bess_summary.loc[D, "id_incr_eur"] >= -tol))
    checks.append(("CCGT-only ID increment >= 0", ccgt_id_incr >= -tol))
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return all(ok for _, ok in checks)
