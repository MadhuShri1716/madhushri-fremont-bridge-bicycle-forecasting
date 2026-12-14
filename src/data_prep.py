"""Load, validate and clean the Fremont Bridge hourly counts.

Run directly to write data/fremont_hourly_clean.csv and to print the
imputation back-test:  python src/data_prep.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter.csv"
CLEAN = ROOT / "data" / "fremont_hourly_clean.csv"
START, END = "2023-01-01 00:00", "2026-11-30 23:00"
COLS = ["total", "west", "east"]
SITE = "Fremont Bridge Sidewalks, south of N 34th St"
RAW_COLUMNS = {            # exact header in the City's file -> short name
    "Date": "date",
    f"{SITE} Total": "total",
    f"{SITE} Cyclist West Sidewalk": "west",
    f"{SITE} Cyclist East Sidewalk": "east",
}
MIN_ZERO_RUN = 24          # a full day of zeros cannot be real demand here
WEEKS = (1, 2, 3, 4)       # reference weeks on each side of a gap


def read_raw_csv(path=RAW):
    """Read the raw file, matching columns by name so their order cannot matter."""
    # Read the header as plain data: pandas would otherwise rename repeated columns.
    header = pd.read_csv(path, header=None, nrows=1, dtype=str).iloc[0].tolist()
    missing = [c for c in RAW_COLUMNS if c not in header]
    repeated = [c for c in RAW_COLUMNS if header.count(c) > 1]
    if missing or repeated:
        raise ValueError(f"Unexpected columns in {path}. Missing: {missing or 'none'}. "
                         f"Repeated: {repeated or 'none'}. Found: {header}")
    df = pd.read_csv(path, usecols=list(RAW_COLUMNS))
    return df.rename(columns=RAW_COLUMNS)[["date"] + COLS]


def load_raw():
    """Analysis window on a complete, sorted hourly index."""
    df = read_raw_csv()
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y %I:%M:%S %p")
    df = df.set_index("date").sort_index()
    if df.index.has_duplicates:
        raise ValueError("duplicate timestamps in raw file")
    return df.reindex(pd.date_range(START, END, freq="h", name="date"))


def classify(df):
    """Label each hour: observed, dst, blank (empty cell) or outage (false zeros)."""
    status = pd.Series("observed", index=df.index)
    blank = df["total"].isna()
    status[blank] = "blank"
    # The clock jumps 02:00 -> 03:00 on the second Sunday of March.
    i = df.index
    status[blank & (i.month == 3) & (i.dayofweek == 6) & (i.hour == 2)
           & (i.day >= 8) & (i.day <= 14)] = "dst"

    zero = df["total"].eq(0)
    run = (zero != zero.shift()).cumsum()
    length = zero.groupby(run).transform("sum")
    outage = zero & (length >= MIN_ZERO_RUN)
    # The hour in which the counter died is only partly recorded.
    first = outage & ~outage.shift(fill_value=False)
    partial = first.shift(-1, fill_value=False)
    status[outage | partial] = "outage"
    return status


def seasonal_median(s, when):
    """Median of the same weekday and hour in the 4 weeks either side."""
    refs = [s.reindex(when + pd.Timedelta(weeks=sign * k)).to_numpy()
            for k in WEEKS for sign in (-1, 1)]
    return pd.DataFrame(np.array(refs).T, index=when).median(axis=1)


def flag_templated(df):
    """Flag days whose hourly shape is a near-exact rescaled copy of the week before.

    For each busy hour, compare (a) the west share and (b) the share of the day's
    total with the same hour one week earlier, divided by the variance that
    independent counts would show. Real counts give ratios around 1 or more;
    ratios near 0 on both tests mean the hours were generated, not counted.
    """
    d = df.dropna().copy()
    d = d[d["total"] > 0]
    d["share"] = d["west"] / d["total"]
    d["prof"] = d["total"] / d["total"].resample("D").transform("sum")
    prev = d.copy()
    prev.index = prev.index + pd.Timedelta(days=7)
    j = d.join(prev, rsuffix="_p", how="inner")
    j = j[(j["total"] >= 50) & (j["total_p"] >= 50)]
    inv_n = 1 / j["total"] + 1 / j["total_p"]
    j["r_share"] = (j["share"] - j["share_p"]) ** 2 / (j["share"] * (1 - j["share"]) * inv_n)
    day_n, day_n_p = j["total"] / j["prof"], j["total_p"] / j["prof_p"]
    j["r_prof"] = (j["prof"] - j["prof_p"]) ** 2 / (j["prof"] * (1 / day_n + 1 / day_n_p))
    r = j[["r_share", "r_prof"]].resample("D").mean()
    hit = r.index[(r < 0.1).all(axis=1)]
    days = hit.union(hit - pd.Timedelta(days=7))   # the week being copied, too
    return pd.Series(df.index.normalize().isin(days), index=df.index)


def clean():
    raw = load_raw()
    out = raw.copy()
    status = classify(raw)
    out.loc[status.isin(["blank", "outage"]), COLS] = np.nan
    out.loc[status == "dst", COLS] = 0      # the hour does not exist
    gaps = out.index[out["total"].isna()]
    observed = out.copy()
    for c in ("west", "east"):
        out.loc[gaps, c] = seasonal_median(observed[c], gaps).round()
    # Total is imputed from its own history, so Task 2 depends on Total alone.
    out.loc[gaps, "total"] = seasonal_median(observed["total"], gaps).round()
    out["status"] = status
    out["templated"] = flag_templated(observed)
    return out


def backtest_imputation(n=200, hours=134, seed=42):
    """Hide n real 134-hour blocks and score each way of filling them."""
    df = clean()
    s = df["total"].where(df["status"].isin(["observed", "dst"])).astype(float)
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < n:
        a = int(rng.integers(24 * 35, len(s) - 24 * 35 - hours))
        idx = s.index[a:a + hours]
        truth = s.loc[idx]
        if truth.isna().any():
            continue
        m = s.copy()
        m.loc[idx] = np.nan
        fills = {
            "Leave as zero": pd.Series(0.0, idx),
            "Linear interpolation": m.interpolate().loc[idx],
            "Copy previous week": pd.Series(
                m.reindex(idx - pd.Timedelta(weeks=1)).to_numpy(), idx),
            "Seasonal median (used)": seasonal_median(m, idx),
        }
        if any(f.isna().any() for f in fills.values()):
            continue
        rows.append({(k, q): v for k, f in fills.items() for q, v in {
            "mae": (f - truth).abs().mean(),
            "bias": 100 * (f.sum() / truth.sum() - 1),
            "ape": 100 * abs(f.sum() / truth.sum() - 1)}.items()})
    r = pd.DataFrame(rows).mean()
    r.index = pd.MultiIndex.from_tuples(r.index)
    return r.unstack().loc[list(fills), ["mae", "ape", "bias"]]


if __name__ == "__main__":
    df = clean()
    CLEAN.parent.mkdir(exist_ok=True)
    df.to_csv(CLEAN)
    print(df["status"].value_counts().to_string())
    assert df[COLS].notna().all().all()
    print(backtest_imputation().round(1).to_string())
    print("saved", CLEAN.relative_to(ROOT))
