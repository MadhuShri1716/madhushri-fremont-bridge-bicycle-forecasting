"""Optional stretch task: hourly forecast of Total crossings, 1-7 December 2026.

Run:  python src/hourly_stretch_forecast.py
Writes CSV files to reports/hourly_stretch/. Existing project code is imported
read-only and no existing output is touched.

Method: hourly forecast = daily Ridge forecast (Task 2) x hourly profile.
The profile is each hour's share of the day, averaged over recent days of the
same type. Only the Total column is used, including for the templated-day flag.

Leakage rules
* The daily model and the profile use only days up to the forecast origin.
* Profile settings are chosen on the development year, before the test year.
* Imputed values are never used: missing and outage hours stay missing.
"""
import numpy as np
import pandas as pd

from data_prep import ROOT, classify, load_raw
from task2_forecast import (DAY, DEV, FIRST_ORIGIN, HOLIDAYS, ORIGIN, RESULTS, TEST, WEEK,
                            make_features, ridge_forecast)

OUT = ROOT / "reports" / "hourly_stretch"
HOURS = range(24)
PROFILE_WEEKS = [2, 3, 4, 8, 12, 26]
GROUPINGS = {"each weekday": [[0], [1], [2], [3], [4], [5], [6]],
             "Mon-Thu pooled": [[0, 1, 2, 3], [4], [5], [6]]}
HOLIDAY_SHAPES = ["own weekday", "Sunday"]


def prepare(total):
    """Split hourly Total into what the daily model and the profile may use."""
    status = classify(total.to_frame("total"))
    observed = total.where(status == "observed")        # blank, outage, dst -> NaN
    gap_day = status.isin(["blank", "outage"]).resample("D").max()
    daily = observed.resample("D").sum().astype(float).mask(gap_day)
    grid = pd.DataFrame(observed.to_numpy().reshape(-1, 24),
                        index=observed.index[::24], columns=HOURS)
    return observed, daily, grid


def template_hits(grid):
    """Days whose hourly shape is a near-exact rescaled copy of a week earlier.

    Same test as Task 1 but on Total only: the squared change in each busy hour's
    share of the day, divided by the variance that real counts would show.
    """
    n = grid.sum(axis=1)
    share = grid.div(n, axis=0)
    before, n_before, share_before = (x.shift(7) for x in (grid, n, share))
    noise = share.mul(1 / n + 1 / n_before, axis=0)
    ratio = ((share - share_before) ** 2 / noise).where((grid >= 50) & (before >= 50))
    return ratio.index[ratio.mean(axis=1) < 0.1]


def with_source_week(hits):
    """A detected copy also marks the day it was copied from."""
    return hits.union(hits - WEEK)


def profile(grid, hits, origin, day, weeks, groups, holiday_shape):
    """Share of the day's crossings in each hour, from complete days up to `origin`."""
    past = grid[:origin].dropna()
    known = with_source_week(hits[hits <= origin])      # only what was detectable by then
    past = past[~past.index.isin(known) & ~past.index.isin(HOLIDAYS)]
    weekday = 6 if day in HOLIDAYS and holiday_shape == "Sunday" else day.dayofweek
    group = next(g for g in groups if weekday in g)
    used = past[past.index.dayofweek.isin(group)].iloc[-weeks * len(group):]
    return (used.sum() / used.to_numpy().sum()).to_numpy()


def forecast_week(daily_fc, grid, hits, origin, weeks, grouping, holiday_shape):
    """168 hourly values: each daily forecast split by its profile."""
    days = pd.date_range(origin + DAY, periods=7)
    return np.concatenate([f * profile(grid, hits, origin, d, weeks, GROUPINGS[grouping],
                                       holiday_shape) for d, f in zip(days, daily_fc)])


def backtest(observed, grid, hits, daily_fc, origins, **settings):
    templated = with_source_week(hits)
    rows = []
    for o in origins:
        t = pd.date_range(o + DAY, periods=168, freq="h")
        rows.append(pd.DataFrame({
            "origin": o, "time": t, "actual": observed.reindex(t).to_numpy(),
            "model": forecast_week(daily_fc[o], grid, hits, o, **settings),
            "seasonal_naive": observed.reindex(t - WEEK).to_numpy()}))
    r = pd.concat(rows, ignore_index=True)
    r["templated"] = r["time"].dt.normalize().isin(templated)
    # Both methods are scored on the same really observed hours.
    r["comparable"] = r["actual"].notna() & r["seasonal_naive"].notna()
    r["scored"] = r["comparable"] & ~r["templated"]
    return r


def score(r, method):
    e = r[method] - r["actual"]
    return {"hours": len(r), "MAE": e.abs().mean(),
            "WAPE_pct": 100 * e.abs().sum() / r["actual"].sum(),
            "bias_pct": 100 * e.sum() / r["actual"].sum()}


def round_to_total(x, total):
    """Round hours to whole crossings that still add up to the daily forecast."""
    low = np.floor(x).astype(int)
    low[np.argsort(low - x)[:int(total - low.sum())]] += 1
    return low


def check_no_leakage(total, origin, alpha, window, settings):
    """Corrupt all hours after the origin, rebuild everything, compare forecasts."""
    def run(series):
        _, daily, grid = prepare(series)
        table = pd.concat([make_features(daily, o) for o in pd.date_range(FIRST_ORIGIN, origin)],
                          ignore_index=True)
        fc = ridge_forecast(table, daily, origin, alpha, window)
        return forecast_week(fc, grid, template_hits(grid), origin, **settings)
    bad = total.copy()
    later = bad.index >= origin + DAY
    bad[later] = np.random.default_rng(0).integers(1, 2000, later.sum())
    assert np.allclose(run(total), run(bad)), "future data reached the forecast"


def main():
    total = load_raw()["total"]
    observed, daily, grid = prepare(total)
    hits = template_hits(grid)

    # Daily forecasts: the Task 2 model with its saved settings.
    saved = pd.read_csv(RESULTS / "task2_model_summary.csv", index_col="item")["value"]
    alpha = float(saved["alpha"])
    window = None if saved["window"] == "all history" else 365
    table = pd.concat([make_features(daily, o) for o in pd.date_range(FIRST_ORIGIN, ORIGIN)],
                      ignore_index=True)
    daily_fc = {o: ridge_forecast(table, daily, o, alpha, window)
                for o in [*DEV, *TEST, ORIGIN]}

    # 1. Choose the profile settings on the development year only.
    tuning = []
    for weeks in PROFILE_WEEKS:
        for grouping in GROUPINGS:
            for shape in HOLIDAY_SHAPES:
                s = {"weeks": weeks, "grouping": grouping, "holiday_shape": shape}
                r = backtest(observed, grid, hits, daily_fc, DEV, **s)
                tuning.append({**s, **score(r[r["scored"]], "model")})
    tuning = pd.DataFrame(tuning)
    best = tuning.loc[tuning["MAE"].idxmin()]
    settings = {k: best[k] for k in ("weeks", "grouping", "holiday_shape")}
    settings["weeks"] = int(settings["weeks"])
    for o in (TEST[10], TEST[30], TEST[51]):
        check_no_leakage(total, o, alpha, window, settings)

    # 2. Score the chosen settings on the test year.
    dev = backtest(observed, grid, hits, daily_fc, DEV, **settings).assign(period="development")
    test = backtest(observed, grid, hits, daily_fc, TEST, **settings).assign(period="test")
    s, d = test[test["scored"]], dev[dev["scored"]]
    hour, winter = s["time"].dt.hour, s["time"].dt.month.isin([11, 12, 1, 2])
    subsets = {
        "development year": d,
        # December 2025 is fully templated, so this is the only December scored.
        "development year, December 2024": d[d["time"].dt.strftime("%Y-%m") == "2024-12"],
        "test year": s,
        "test year, including templated hours": test[test["comparable"]],
        "test year, 06:00 to 21:59": s[hour.between(6, 21)],
        "test year, 22:00 to 05:59": s[~hour.between(6, 21)],
        "test year, November to February": s[winter],
    }
    metrics = pd.DataFrame([{"subset": k, "method": m, **score(v, m)}
                            for k, v in subsets.items() for m in ("model", "seasonal_naive")])

    # Paired bootstrap of whole weeks for the MAE difference.
    diff = (s["model"] - s["actual"]).abs() - (s["seasonal_naive"] - s["actual"]).abs()
    wk = diff.groupby(s["origin"]).agg(["sum", "count"])
    pick = np.random.default_rng(0).integers(0, len(wk), (10000, len(wk)))
    boot = wk["sum"].to_numpy()[pick].sum(1) / wk["count"].to_numpy()[pick].sum(1)

    # If the daily total were known exactly, how much error would the split leave?
    full = s.assign(day=s["time"].dt.normalize())
    full = full[full.groupby("day")["actual"].transform("count") == 24]
    by_day = full.groupby("day")[["actual", "model"]].transform("sum")
    split_only = (full["model"] * by_day["actual"] / by_day["model"] - full["actual"]).abs().mean()

    # 80% range: actual / forecast by hour of day. Checked with development-year ranges.
    def ranges(r):
        return (r["actual"] / r["model"]).groupby(r["time"].dt.hour).quantile([0.1, 0.9]).unstack()

    def coverage(r, q):
        h = r["time"].dt.hour
        return 100 * r["actual"].between(r["model"] * h.map(q[0.1]), r["model"] * h.map(q[0.9])).mean()

    summary = pd.Series({
        **settings, "daily_alpha": alpha, "daily_window": saved["window"],
        "mae_diff": diff.mean(), "mae_diff_lo": np.quantile(boot, 0.025),
        "mae_diff_hi": np.quantile(boot, 0.975),
        "weeks_model_better": int((wk["sum"] < 0).sum()), "weeks_scored": len(wk),
        "mae_complete_days": (full["model"] - full["actual"]).abs().mean(),
        "mae_if_daily_total_known": split_only,
        "mean_actual_per_hour": s["actual"].mean(),
        "dev_range_coverage_pct": coverage(s, ranges(d)),
        "published_range_winter_coverage_pct": coverage(s[winter], ranges(s)),
        "templated_days": len(with_source_week(hits)),
    }, name="value")

    # 3. Forecast 1-7 December 2026 from data up to 30 November.
    x = forecast_week(daily_fc[ORIGIN], grid, hits, ORIGIN, **settings)
    t = pd.date_range(ORIGIN + DAY, periods=168, freq="h")
    q = ranges(s)
    forecast = pd.DataFrame({
        "time": t, "weekday": t.day_name(),
        "forecast": np.concatenate([round_to_total(x[i * 24:(i + 1) * 24], round(daily_fc[ORIGIN][i]))
                                    for i in range(7)]),
        "low_80": (x * q[0.1].to_numpy()[t.hour]).round().astype(int),
        "high_80": (x * q[0.9].to_numpy()[t.hour]).round().astype(int),
        "seasonal_naive": observed.reindex(t - WEEK).astype(int).to_numpy()})

    OUT.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(OUT / "hourly_forecast_1-7_Dec_2026.csv", index=False)
    pd.concat([dev, test]).round(2).to_csv(OUT / "hourly_backtest_predictions.csv", index=False)
    metrics.round(4).to_csv(OUT / "hourly_backtest_metrics.csv", index=False)
    tuning.round(4).to_csv(OUT / "hourly_tuning.csv", index=False)
    summary.to_csv(OUT / "hourly_model_summary.csv", index_label="item")
    print(tuning.round(2).to_string(index=False))
    print(metrics.round(1).to_string(index=False))
    print(summary.to_string())
    print(forecast.groupby(forecast["time"].dt.date)[["forecast", "seasonal_naive"]].sum())


if __name__ == "__main__":
    main()
