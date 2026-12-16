"""The main thesis figures. Every function draws one figure and returns it.

Colours come from palette.py so each concept keeps one colour across figures:
CCGT = navy, BESS = teal / grey (standalone), co-location = rust, ID = gold.
"""
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from . import config as cfg
from .palette import (NAVY, TEAL, TEAL_LIGHT, TEAL_DARK, GOLD, RUST, PLUM, SLATE, GREY, INK,
                      MONTH_COLORS, apply_style)

apply_style(plt)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "axes.titleweight": "bold",
                     "axes.titlesize": 12, "axes.labelsize": 11, "legend.frameon": False})

_k = FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v/1e3:,.0f}k")


def _grid(ax, axis="both"):
    ax.grid(True, axis=axis, ls="--", alpha=.3)
    ax.set_axisbelow(True)


def _label_bar(ax, x, top, value, pad, fs=10):
    ax.text(x, top + pad, f"{value/1e3:,.0f}k", ha="center", va="bottom", fontsize=fs, color=INK)


# ═════════════════════════════════════════════════════════════════════════════
# CCGT
# ═════════════════════════════════════════════════════════════════════════════
def forward_curves(q_css, m_css, year=None):
    """Pre-delivery CSS: quarterly contracts (dashed) until the Q->M roll, then
    monthly contracts (solid), on a 'months before delivery' axis."""
    year = year or cfg.DELIVERY_YEAR
    fig, ax = plt.subplots(figsize=(11, 4.5))
    qcol = [NAVY, TEAL, PLUM, RUST]
    for q, s in q_css.items():
        start = pd.Timestamp(f"{year}-{(q-1)*3+1:02d}-01")
        s = s[s.index < start - pd.DateOffset(months=cfg.M_CAP_MONTHS)]
        if len(s):
            ax.plot(-(start - s.index).days / 30.44, s.values, ls="--", lw=1.3, color=qcol[q - 1],
                    label=f"Q{q} {year} (quarterly)")
    for i, (m, s) in enumerate(m_css.items()):
        if len(s):
            mt = -(pd.Timestamp(f"{year}-{m:02d}-01") - s.index).days / 30.44
            ax.plot(mt, s.values, lw=1.4, color=MONTH_COLORS[m - 1], label=f"M{m:02d}")
    ax.axhline(0, color=GREY, lw=.8)
    ax.axvline(-cfg.M_CAP_MONTHS, color=GREY, ls=":", lw=1.2)
    ax.text(-cfg.M_CAP_MONTHS - .2, ax.get_ylim()[1], "Q→M roll ", va="top", ha="right", fontsize=9, color=GREY)
    ax.set_xlabel("Months before delivery")
    ax.set_ylabel("Peak CSS [EUR/MWh]")
    ax.set_title(f"Forward clean spark spread, delivery year {year}")
    ax.legend(ncol=8, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, -0.15))
    _grid(ax)
    fig.tight_layout()
    return fig


def hedge_example(stitched, strat, month, year=None):
    """One delivery month: the forward CSS with the Rolling Intrinsic lock/unlock
    events and the Intrinsic tranche locks."""
    year = year or cfg.DELIVERY_YEAR
    s = stitched[month]
    r, t = strat["Rolling Intrinsic"][month], strat["Intrinsic"][month]
    ds = pd.Timestamp(f"{year}-{month:02d}-01")
    roll = ds - pd.DateOffset(months=cfg.M_CAP_MONTHS)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.axvspan(roll, ds, color=NAVY, alpha=.07, lw=0)
    ax.text(roll, 1.0, "  monthly contract", transform=ax.get_xaxis_transform(), va="top", fontsize=9, color=NAVY)
    ax.text(s.index.min(), 1.0, "  quarterly contract", transform=ax.get_xaxis_transform(), va="top", fontsize=9, color=GREY)
    ax.plot(s.index, s.values, color=SLATE, lw=1.1, label="Forward CSS")
    ls = r["locked_series"].dropna()
    ax.plot(ls.index, ls.values, ".", ms=2, color=PLUM, label="Rolling Intrinsic: locked level")
    ev = r["events"]
    for typ, mk, col, lab in [("initial_lock", "*", TEAL, "Initial lock"), ("relock", "^", TEAL, "Re-lock"),
                              ("unlock", "v", RUST, "Unlock (spread banked)")]:
        e = ev[ev["type"] == typ]
        if len(e):
            ax.scatter(e["date"], e["css"], marker=mk, s=70 if mk == "*" else 30, color=col,
                       edgecolor=INK, lw=.4, zorder=5, label=lab)
    tl = t["events"][t["events"]["type"] == "tranche_lock"]
    ax.scatter(tl["date"], tl["css"], marker="o", s=45, facecolor="white", edgecolor=NAVY, lw=1.4,
               zorder=6, label=f"Intrinsic tranche lock ({len(tl)}/{cfg.N_TRANCHES})")
    ax.axhline(0, color=GREY, ls="--", lw=.9)
    n_un = int((ev["type"] == "unlock").sum())
    ax.set_title(f"Hedging the M{month:02d}/{year} contract: {n_un} Rolling Intrinsic round-trips, "
                 f"banked {r['total_banked']:.0f} EUR/MWh")
    ax.set_ylabel("Peak CSS [EUR/MWh]")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.legend(ncol=3, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.1))
    _grid(ax)
    fig.tight_layout()
    return fig


def ccgt_strategy_revenue(annual):
    """Annual CCGT revenue by hedging strategy: physical DA + ID (identical for
    every strategy) plus the financial leg (hatched)."""
    names = ["Spot only", "Intrinsic", "Rolling Intrinsic"]
    a = annual.loc[names]
    x = np.arange(len(names)); w = .45
    da, idv, fin = a["DA_phys"].values, a["ID_phys"].values, a["FIN"].values
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.bar(x, da, w, color=NAVY, label="Physical: day-ahead dispatch")
    ax.bar(x, idv, w, bottom=da, color=GOLD, label="Physical: intraday re-dispatch")
    phys = da + idv
    ax.bar(x, fin, w, bottom=np.where(fin >= 0, phys, 0), color=TEAL, hatch="//", edgecolor="white",
           lw=.5, label="Financial: forward hedge P&L")
    tot = phys + fin
    pad = tot.max() * .015
    for xi, top, t in zip(x, np.maximum(phys + np.maximum(fin, 0), phys), tot):
        _label_bar(ax, xi, top, t, pad, fs=11)
    ax.axhline(0, color=GREY, lw=.8)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("Annual revenue, 1 MW [EUR]"); ax.yaxis.set_major_formatter(_k)
    ax.set_title("CCGT annual revenue by hedging strategy")
    ax.legend(fontsize=9.5, loc="upper left", bbox_to_anchor=(0, -0.08))
    _grid(ax, "y")
    fig.tight_layout()
    return fig


def ccgt_dispatch_week(da, week_start):
    """One week: DA CSS (top) and the unit-commitment output (bottom). Shows the
    plant riding through short negative spreads (min up time, start costs)."""
    w0 = pd.Timestamp(week_start); w1 = w0 + pd.Timedelta(days=7)
    win = da[(da.index >= w0) & (da.index < w1)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    v = win["css"].values
    a1.fill_between(win.index, v, 0, where=v >= 0, step="post", color=TEAL, alpha=.6, lw=0, label="CSS > 0")
    a1.fill_between(win.index, v, 0, where=v < 0, step="post", color=RUST, alpha=.55, lw=0, label="CSS < 0")
    a1.axhline(0, color=GREY, lw=.8)
    a1.set_ylabel("DA CSS [EUR/MWh]")
    a1.legend(fontsize=9, loc="upper right", ncol=2)
    a1.set_title(f"CCGT day-ahead dispatch, week of {w0.date()}")
    _grid(a1)
    a2.fill_between(win.index, 0, win["eff"].values, step="post", color=NAVY, alpha=.8, lw=0, label="Output")
    a2.step(win.index, win["u"].values, where="post", color=INK, lw=.8, ls=":", label="Committed")
    a2.set_ylim(0, 1.45); a2.set_yticks([0, .5, 1]); a2.set_ylabel("Output [MW]")
    a2.legend(fontsize=9, loc="upper right", ncol=2)
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%a %d/%m"))
    _grid(a2)
    fig.tight_layout()
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# BESS
# ═════════════════════════════════════════════════════════════════════════════
def bess_revenue(bess_summary):
    """Annual standalone BESS revenue by duration: DA + intraday increment."""
    D = list(bess_summary.index)
    x = np.arange(len(D)); w = .5
    da, inc = bess_summary["da_eur"].values, bess_summary["id_incr_eur"].values
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.bar(x, da, w, color=TEAL_LIGHT, edgecolor="white", label="Day-ahead arbitrage")
    ax.bar(x, inc, w, bottom=da, color=TEAL_DARK, edgecolor="white", label="Intraday re-optimisation")
    pad = (da + inc).max() * .015
    for xi, t in zip(x, da + inc):
        _label_bar(ax, xi, t, t, pad, fs=11)
    ax.set_xticks(x); ax.set_xticklabels([f"{d}h ({d} MWh)" for d in D])
    ax.set_xlabel("BESS duration"); ax.set_ylabel("Annual revenue, 1 MW [EUR]")
    ax.yaxis.set_major_formatter(_k)
    ax.set_title("Standalone BESS revenue: day-ahead + intraday")
    ax.legend(fontsize=9.5, loc="upper left")
    _grid(ax, "y")
    fig.tight_layout()
    return fig


def bess_week(da_prices, sched, duration_h, week_start):
    """One week of DA arbitrage: price (top) and charge/discharge (bottom)."""
    w0 = pd.Timestamp(week_start); w1 = w0 + pd.Timedelta(days=7)
    p = da_prices[(da_prices.index >= w0) & (da_prices.index < w1)]
    s = sched.loc[p.index]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    a1.step(p.index, p.values, where="post", color=NAVY, lw=1.2)
    a1.axhline(0, color=GREY, lw=.8)
    a1.set_ylabel("DA price [EUR/MWh]")
    a1.set_title(f"{duration_h}h BESS day-ahead dispatch, week of {w0.date()}")
    _grid(a1)
    bw = 1 / 24 * .8
    a2.bar(s.index, s["discharge"], width=bw, align="edge", color=TEAL, label="Discharge")
    a2.bar(s.index, -s["charge"], width=bw, align="edge", color=GREY, label="Charge")
    a2.axhline(0, color=GREY, lw=.6)
    a2.set_ylabel("Power [MW]"); a2.set_ylim(-1.15, 1.15)
    a2.legend(fontsize=9, loc="upper right", ncol=2)
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%a %d/%m"))
    _grid(a2)
    fig.tight_layout()
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# Co-location
# ═════════════════════════════════════════════════════════════════════════════
def colocation_overall(coloc, ccgt_fin_eur):
    """Headline: CCGT alone vs BESS alone vs co-location, by BESS duration. The
    CCGT's forward-hedge P&L (hatched) belongs to the CCGT, so it sits under
    both the CCGT-alone and the co-location bars."""
    D = list(coloc.index)
    x = np.arange(len(D)); w = .26
    ccgt_p = coloc["ccgt_only_total_eur"].values
    bess_p = coloc["bess_standalone_total_eur"].values
    joint_p = coloc["joint_total_eur"].values
    fin = np.full(len(D), ccgt_fin_eur)
    fig, ax = plt.subplots(figsize=(9.5, 6))
    hatch = dict(hatch="/////", edgecolor="white", lw=.5)
    ax.bar(x - w, fin, w, color=NAVY, alpha=.75, **hatch, label="CCGT forward hedge (Rolling Intrinsic)")
    ax.bar(x - w, ccgt_p, w, bottom=fin, color=NAVY, label="CCGT alone, physical (DA + ID)")
    ax.bar(x, bess_p, w, color=SLATE, label="BESS alone (DA + ID)")
    ax.bar(x + w, fin, w, color=NAVY, alpha=.75, **hatch)
    ax.bar(x + w, joint_p, w, bottom=fin, color=RUST, label="Co-location, physical (DA + ID, shared connection)")
    pad = (fin + np.maximum(ccgt_p, joint_p)).max() * .015
    for i in range(len(D)):
        _label_bar(ax, x[i] - w, fin[i] + ccgt_p[i], fin[i] + ccgt_p[i], pad)
        _label_bar(ax, x[i], bess_p[i], bess_p[i], pad)
        _label_bar(ax, x[i] + w, fin[i] + joint_p[i], fin[i] + joint_p[i], pad)
    ax.set_xticks(x); ax.set_xticklabels([f"{d}h BESS" for d in D])
    ax.set_ylabel("Annual revenue, 1 MW each [EUR]"); ax.yaxis.set_major_formatter(_k)
    ax.set_title("Co-location vs standalone assets")
    ax.legend(fontsize=9.5, loc="upper left", bbox_to_anchor=(0, -0.08))
    _grid(ax, "y")
    fig.tight_layout()
    return fig


def cost_of_sharing(coloc, durations=(2, 4)):
    """BESS revenue on its own connection vs inside the co-located site."""
    c = coloc.loc[list(durations)]
    x = np.arange(len(durations)); w = .32
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    std, jnt = c["bess_standalone_total_eur"].values, c["joint_bess_total_eur"].values
    ax.bar(x - w / 2, std, w, color=SLATE, label="Standalone (own connection)")
    ax.bar(x + w / 2, jnt, w, color=RUST, label="Co-located (shared connection)")
    pad = std.max() * .015
    for i in range(len(x)):
        _label_bar(ax, x[i] - w / 2, std[i], std[i], pad)
        _label_bar(ax, x[i] + w / 2, jnt[i], jnt[i], pad)
        ax.text(x[i] + w / 2, jnt[i] + pad * 6, f"{(jnt[i]-std[i])/std[i]*100:+.0f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold", color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"{d}h BESS" for d in durations])
    ax.set_ylabel("Annual BESS revenue [EUR]"); ax.yaxis.set_major_formatter(_k)
    ax.set_ylim(top=std.max() * 1.25)
    ax.set_title("Cost of sharing the connection (BESS leg)")
    ax.legend(fontsize=9.5, loc="upper left", bbox_to_anchor=(0, -0.08))
    _grid(ax, "y")
    fig.tight_layout()
    return fig


def colocation_week(ccgt_only_da, bess_da_sched, joint_da, duration_h, week_start):
    """One week, before vs after: each asset on its own connection (top) and
    co-located on the shared connection (middle); DA price and CSS (bottom)."""
    w0 = pd.Timestamp(week_start); w1 = w0 + pd.Timedelta(days=7)
    idx = joint_da.index[(joint_da.index >= w0) & (joint_da.index < w1)]
    j, c, b = joint_da.loc[idx], ccgt_only_da.loc[idx], bess_da_sched.loc[idx]
    bw = 1 / 24 * .8
    fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(12, 9), sharex=True,
                                     gridspec_kw={"height_ratios": [2.2, 2.2, 1.4]})
    for ax, ccgt_u, ch, dis, title in [
            (a0, c["u"], b["charge"], b["discharge"], "Before: each asset on its own connection"),
            (a1, j["ccgt_u"], j["charge"], j["discharge"], f"After: co-located on one 1 MW connection ({duration_h}h BESS)")]:
        ax.fill_between(idx, 0, ccgt_u.values, step="post", color=NAVY, alpha=.5, lw=0, label="CCGT committed")
        ax.bar(idx, dis.values, width=bw, align="edge", color=TEAL, label="BESS discharge")
        ax.bar(idx, -ch.values, width=bw, align="edge", color=GREY, label="BESS charge")
        ax.axhline(0, color=GREY, lw=.6)
        ax.set_ylim(-1.15, 1.15); ax.set_ylabel("[MW]")
        ax.set_title(title, fontsize=11)
        _grid(ax)
    a0.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    a2.step(idx, j["price"].values, where="post", color=NAVY, lw=1.1, label="DA power price")
    a2.step(idx, j["css"].values, where="post", color=GOLD, lw=1.1, label="Clean spark spread")
    a2.axhline(0, color=GREY, lw=.6)
    a2.set_ylabel("[EUR/MWh]")
    a2.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%a %d/%m"))
    _grid(a2)
    fig.tight_layout()
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# Stochastic
# ═════════════════════════════════════════════════════════════════════════════
_ASSET_COL = {"CCGT_standalone_eur": NAVY, "BESS_standalone_eur": TEAL, "Coloc_eur": RUST}


def mc_distributions(base, mc, assets):
    """Monte Carlo revenue distribution per configuration vs the 2025 baseline."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (col, lbl) in zip(axes, assets.items()):
        v = mc[col + "_per_mw_yr"].values
        b = base[col + "_per_mw_yr"]
        ax.hist(v, bins=18, color=_ASSET_COL[col], alpha=.85, edgecolor="white")
        ax.axvline(b, color=INK, lw=2.2, label=f"2025 baseline: {b/1e3:,.0f}k")
        ax.axvline(v.mean(), color=INK, lw=1.4, ls="--", label=f"MC mean: {v.mean()/1e3:,.0f}k")
        ax.set_title(lbl); ax.set_xlabel("Revenue [EUR/MW/yr]")
        ax.xaxis.set_major_formatter(_k)
        _grid(ax)
    top = max(a.get_ylim()[1] for a in axes) * 1.3
    for ax in axes:
        ax.set_ylim(0, top)
        ax.legend(fontsize=9, loc="upper left")
    axes[0].set_ylabel(f"Scenarios (n = {len(mc)})")
    fig.suptitle("Revenue under 400 market scenarios", fontweight="bold")
    fig.tight_layout()
    return fig


def mc_premium(mc):
    """The decision metric: co-location minus the best standalone asset,
    computed within each scenario."""
    v = mc["premium_per_mw_yr"].values
    win = (v > 0).mean() * 100
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
    a1.hist(v, bins=24, color=RUST, alpha=.85, edgecolor="white")
    a1.axvline(0, color=GREY, lw=1.2)
    a1.axvline(v.mean(), color=INK, lw=1.5, ls="--", label=f"mean {v.mean()/1e3:,.0f}k")
    a1.set_xlabel("Co-location premium [EUR/MW/yr]"); a1.set_ylabel("Scenarios")
    a1.xaxis.set_major_formatter(_k)
    a1.set_title("Premium over the best standalone asset")
    a1.legend(fontsize=9.5)
    _grid(a1)
    vs = np.sort(v)
    a2.barh(np.arange(len(vs)), vs, color=np.where(vs > 0, TEAL, RUST), height=1.0)
    a2.axvline(0, color=GREY, lw=1)
    a2.set_yticks([]); a2.set_ylabel("Scenarios (sorted)")
    a2.set_xlabel("Co-location premium [EUR/MW/yr]"); a2.xaxis.set_major_formatter(_k)
    a2.set_title(f"Co-location wins in {win:.0f}% of scenarios")
    _grid(a2, "x")
    fig.tight_layout()
    return fig


def tornado(results, title="What drives the result"):
    """results: list of (label, coef Series, r2). Standardised regression effects."""
    fig, axes = plt.subplots(1, len(results), figsize=(6.2 * len(results), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (lbl, coef, r2) in zip(axes, results):
        coef = coef.reindex(results[0][1].index)       # same row order in every panel
        y = np.arange(len(coef))
        ax.barh(y, coef.values, color=np.where(coef.values > 0, TEAL, RUST), height=.6)
        ax.set_yticks(y); ax.set_yticklabels(coef.index)
        for yi, val in zip(y, coef.values):
            ax.text(val, yi, f" {val:+.2f} ", va="center", ha="left" if val >= 0 else "right", fontsize=9, color=INK)
        ax.axvline(0, color=GREY, lw=1)
        lim = max(abs(coef.values).max() * 1.35, .1)
        ax.set_xlim(-lim, lim)
        ax.set_title(f"{lbl}  (R² = {r2:.2f})", fontsize=11)
        ax.set_xlabel("SD of outcome per SD of shock")
        _grid(ax, "x")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig
