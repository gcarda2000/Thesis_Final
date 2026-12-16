"""Data loaders and clean-spark-spread (CSS) construction."""
import re

import numpy as np
import pandas as pd

from . import config as cfg


def _clip(series):
    """Restrict to the QUICK_TEST window (whole days) when it is switched on."""
    if not cfg.QUICK_TEST:
        return series
    start = pd.Timestamp(cfg.QUICK_TEST_START)
    end = start + pd.Timedelta(days=cfg.QUICK_TEST_DAYS)
    return series.loc[start:end - pd.Timedelta(seconds=1)]


# ── Spot prices ──────────────────────────────────────────────────────────────
def load_da_power(year=None, data_dir=None, clip=True):
    """Hourly German day-ahead price [EUR/MWh] for one year.

    The source file is 15-min from Oct 2025 (German DA went to 15-min
    settlement); the DA leg of the model is hourly by design, so it is always
    resampled to hourly. Missing hours (DST spring-forward) are forward-filled."""
    year = year or cfg.DELIVERY_YEAR
    data_dir = data_dir or cfg.DATA_DIR
    raw = pd.read_csv(data_dir / cfg.POWER_FILE, index_col=0, parse_dates=True)
    s = raw.loc[f"{year}-01-01":f"{year}-12-31", cfg.POWER_PRICE_COL]
    s = s.resample("1h").first().ffill()
    s.name = "da_price"
    return _clip(s) if clip else s


def load_id_prices(year=None, data_dir=None, clip=True):
    """15-min German intraday (ID1 index) price [EUR/MWh] for one year."""
    year = year or cfg.DELIVERY_YEAR
    data_dir = data_dir or cfg.DATA_DIR
    path = data_dir / cfg.ID_SUBDIR / cfg.ID_FILE_TMPL.format(year=year)
    raw = pd.read_csv(path, index_col=0, parse_dates=True)
    raw.columns = [c.strip() for c in raw.columns]
    s = pd.to_numeric(raw.loc[f"{year}-01-01":f"{year}-12-31", cfg.ID_PRICE_COL], errors="coerce")
    s = s.ffill()
    s.name = "id_price"
    return _clip(s) if clip else s


def load_gas_carbon_daily(year=None, data_dir=None):
    """Daily TTF gas and EUA carbon prices for `year`, forward-filled over
    weekends/holidays (starting from the previous December)."""
    year = year or cfg.DELIVERY_YEAR
    data_dir = data_dir or cfg.DATA_DIR
    ttf = pd.read_csv(data_dir / cfg.GAS_FILE, encoding="utf-8-sig")
    ttf["date"] = pd.to_datetime(ttf["Date"].str.replace(".", "/", regex=False), format="%m/%d/%Y")
    ttf = ttf[["date", "Price"]].rename(columns={"Price": "gas"}).set_index("date").sort_index()

    ets = pd.read_csv(data_dir / cfg.CARBON_FILE, skiprows=1)
    ets["date"] = pd.to_datetime(ets["Date"])
    ets["carbon"] = ets["Primary Market"].fillna(ets["Secondary Market"])
    ets = ets[["date", "carbon"]].set_index("date").sort_index()

    cal = pd.date_range(f"{year-1}-12-01", f"{year}-12-31", freq="D")
    gas_d = ttf["gas"].reindex(cal).ffill()[f"{year}-01-01":f"{year}-12-31"]
    carbon_d = ets["carbon"].reindex(cal).ffill()[f"{year}-01-01":f"{year}-12-31"]
    return gas_d, carbon_d


def build_css(power, gas_d, carbon_d):
    """CSS = power - gas/efficiency - emission_factor * carbon, at the
    resolution of `power` (hourly DA or 15-min ID). The same daily gas and
    carbon prices are used for DA and ID."""
    date = power.index.normalize()
    gas = np.asarray(date.map(gas_d), dtype=float)
    carbon = np.asarray(date.map(carbon_d), dtype=float)
    css = pd.Series(power.values - cfg.HEAT_RATE * gas - cfg.EMISSION_FACTOR * carbon,
                    index=power.index, name="css")
    return css.ffill()


def peak_mask(index):
    """EEX Peak: Mon-Fri, 08:00-20:00."""
    return (index.dayofweek < 5) & (index.hour >= cfg.PEAK_START_HOUR) & (index.hour < cfg.PEAK_END_HOUR)


# ── Forward CSS curves (hedging) ─────────────────────────────────────────────
def load_quarterly_css(year=None, data_dir=None):
    """Quarterly peak CSS contracts for `year`: {q: Series}, each capped at
    Q_CAP_MONTHS of history before its delivery start."""
    year = year or cfg.DELIVERY_YEAR
    data_dir = data_dir or cfg.DATA_DIR
    df = pd.read_csv(data_dir / cfg.CSS_SUBDIR / cfg.Q_CSS_FILE, index_col=0, parse_dates=True)
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    out = {}
    for q in range(1, 5):
        col = f"DE_Q0{q}{year}_P"
        if col not in df.columns:
            continue
        s = df[col].dropna()
        q_start = pd.Timestamp(f"{year}-{(q-1)*3+1:02d}-01")
        s = s[(s.index < q_start) & (s.index >= q_start - pd.DateOffset(months=cfg.Q_CAP_MONTHS))]
        out[q] = s
    return out


def load_monthly_css(year=None, data_dir=None):
    """Monthly peak CSS contracts for `year`: {month: Series}, each capped at
    M_CAP_MONTHS of history before its delivery start."""
    year = year or cfg.DELIVERY_YEAR
    data_dir = data_dir or cfg.DATA_DIR
    df = pd.read_csv(data_dir / cfg.CSS_SUBDIR / cfg.M_CSS_FILE_TMPL.format(year=year),
                     index_col=0, parse_dates=True)
    out = {}
    for col in df.columns:
        m = re.search(r"DE_M(\d{2})", col)
        if not m:
            continue
        month = int(m.group(1))
        s = df[col].dropna()
        start = pd.Timestamp(f"{year}-{month:02d}-01")
        s = s[(s.index < start) & (s.index >= start - pd.DateOffset(months=cfg.M_CAP_MONTHS))]
        out[month] = s
    return dict(sorted(out.items()))


def stitch_forward_curves(q_css, m_css, year=None):
    """One forward CSS curve per delivery month: the quarterly contract up to
    the roll date (M_CAP_MONTHS before delivery), the monthly contract after."""
    year = year or cfg.DELIVERY_YEAR
    out = {}
    for m in range(1, 13):
        start = pd.Timestamp(f"{year}-{m:02d}-01")
        roll = start - pd.DateOffset(months=cfg.M_CAP_MONTHS)
        q_s, m_s = q_css.get(cfg.MONTH_TO_Q[m]), m_css.get(m)
        q_leg = q_s[q_s.index < roll] if q_s is not None and len(q_s) else pd.Series(dtype=float)
        m_leg = m_s[m_s.index >= roll] if m_s is not None and len(m_s) else pd.Series(dtype=float)
        s = pd.concat([q_leg, m_leg]).sort_index()
        out[m] = s[~s.index.duplicated(keep="last")]
    return out


def load_forward_curves(year=None, data_dir=None):
    """Returns (q_css, m_css, stitched) for one delivery year."""
    q = load_quarterly_css(year, data_dir)
    m = load_monthly_css(year, data_dir)
    return q, m, stitch_forward_curves(q, m, year)


def check_data_files(data_dir=None, year=None):
    """Print which input files are present; returns True if all are."""
    year = year or cfg.DELIVERY_YEAR
    data_dir = data_dir or cfg.DATA_DIR
    files = [cfg.POWER_FILE, f"{cfg.ID_SUBDIR}/{cfg.ID_FILE_TMPL.format(year=year)}",
             cfg.GAS_FILE, cfg.CARBON_FILE, f"{cfg.CSS_SUBDIR}/{cfg.Q_CSS_FILE}",
             f"{cfg.CSS_SUBDIR}/{cfg.M_CSS_FILE_TMPL.format(year=year)}"]
    ok = True
    for f in files:
        exists = (data_dir / f).exists()
        ok &= exists
        print(f"  [{'ok' if exists else 'MISSING'}] data/{f}")
    return ok
