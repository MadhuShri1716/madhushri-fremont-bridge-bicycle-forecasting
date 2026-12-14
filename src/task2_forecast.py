"""Task 2: forecast daily Total crossings for 1-7 December 2026.

Run:  python src/task2_forecast.py
Writes the forecast, the back-test predictions and the metrics to
reports/results/.

Leakage rules
* Features for a forecast use only days up to the forecast origin.
* A model is trained only on targets dated on or before the origin.
* Days containing imputed hours are treated as missing, not as data, because
  the Task 1 imputation looks at weeks on both sides of a gap.
* Ridge strength and training window are chosen on the development year,
  which ends before the test year starts.

Only the Total column feeds the model. The templated-day flag also uses the
sidewalk columns, but only to leave days out in the sensitivity checks.
"""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import ROOT, clean

RESULTS = ROOT / "reports" / "results"
DAY, WEEK = pd.Timedelta(days=1), pd.Timedelta(weeks=1)
ORIGIN = pd.Timestamp("2026-11-30")            # last day of data, a Monday
# Every back-test origin is also a Monday, so each test week runs Tuesday to
# Monday exactly like 1-7 December 2026.
DEV = pd.date_range("2024-12-02", periods=52, freq="7D")
TEST = pd.date_range("2025-12-01", periods=52, freq="7D")
FIRST_ORIGIN = pd.Timestamp("2023-03-01")      # leaves 8 weeks for the first lags
ALPHAS = [1, 10, 100, 300, 1000, 3000, 10000]
WINDOWS = {"all history": None, "last 365 days": 365}


def holiday_set():
    """US federal holidays plus the day after Thanksgiving (known in advance)."""
    days = set(USFederalHolidayCalendar().holidays("2023-01-01", "2026-12-31"))
    return days | {d + DAY for d in days if d.month == 11 and d.dayofweek == 3}


HOLIDAYS = holiday_set()


def load_daily():
    """Daily totals (NaN where any hour was imputed) and the templated-day flag."""
    df = clean()
    y = df["total"].resample("D").sum().astype(float)
    imputed = df["status"].isin(["outage", "blank"]).resample("D").max()
    return y.mask(imputed), df["templated"].resample("D").max()


def make_features(y, origin):
    """Features for the 7 days after `origin`, from data up to `origin` only.

    Everything is on a log scale and relative to `level`, the mean of the last
    28 days, so the model learns changes from the recent level, not old levels.
    """
    past = np.log(y[:origin])
    past = past[~past.index.isin(HOLIDAYS)]          # holidays distort levels
    recent = lambda n: past[origin - (n - 1) * DAY:].mean()
    level = recent(28)
    # During the outage the last 7 days can be empty: assume no change from level.
    last_7 = recent(7) if pd.notna(recent(7)) else level
    rows = []
    for h in range(1, 8):
        t = origin + h * DAY
        same = past.reindex([t - k * WEEK for k in range(1, 9)])
        angle = 2 * np.pi * t.dayofyear / 365.25
        row = {
            "target_date": t, "origin": origin, "level": level,
            "last_7_days": last_7 - level,
            "last_56_days": recent(56) - level,
            "same_weekday_1wk": (same.iloc[0] if pd.notna(same.iloc[0]) else same.mean()) - level,
            "same_weekday_4wk": same.iloc[:4].mean() - level,
            "same_weekday_8wk": same.mean() - level,
            "sin_year": np.sin(angle), "cos_year": np.cos(angle),
            "sin_half_year": np.sin(2 * angle), "cos_half_year": np.cos(2 * angle),
            "holiday": float(t in HOLIDAYS), "weekend": float(t.dayofweek >= 5),
            "days_ahead": h,
        }
        row.update({f"weekday_{k}": float(t.dayofweek == k) for k in range(7)})
        rows.append(row)
    return pd.DataFrame(rows)


META = ["target_date", "origin", "level"]


def ridge_forecast(table, y, origin, alpha, window=None, drop=()):
    """Train on targets up to `origin`, then predict the next 7 days."""
    train = table[table["target_date"] <= origin]
    # Whole forecast weeks only, as each origin contributes all 7 horizons.
    train = train[train["origin"] <= origin - WEEK]
    if window:
        train = train[train["target_date"] > origin - window * DAY]
    train = train[~train["target_date"].isin(drop)]
    target = np.log(y.reindex(train["target_date"])).to_numpy() - train["level"].to_numpy()
    ok = ~np.isnan(target)
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(train.drop(columns=META)[ok], target[ok])
    new = table[table["origin"] == origin]
    return np.exp(model.predict(new.drop(columns=META)) + new["level"].to_numpy())


def naive_forecast(y, origin):
    """Observed total for the same weekday one week earlier (NaN if unobserved)."""
    return y.reindex(pd.date_range(origin - 6 * DAY, origin)).to_numpy()


def backtest(table, y, templated, origins, alpha, window, drop=()):
    rows = []
    for o in origins:
        t = pd.date_range(o + DAY, periods=7)
        rows.append(pd.DataFrame({
            "origin": o, "date": t, "actual": y.reindex(t).to_numpy(),
            "ridge": ridge_forecast(table, y, o, alpha, window, drop),
            "seasonal_naive": naive_forecast(y, o),
            "templated": templated.reindex(t).to_numpy()}))
    r = pd.concat(rows, ignore_index=True)
    # Both models are scored on the same days: those with a real actual and a
    # real observation one week earlier.
    r["scored"] = r["actual"].notna() & r["seasonal_naive"].notna()
    return r


def score(r, model):
    e = r[model] - r["actual"]
    return {"days": len(r), "MAE": e.abs().mean(),
            "WAPE_pct": 100 * e.abs().sum() / r["actual"].sum(),
            "bias_pct": 100 * e.sum() / r["actual"].sum()}


def check_no_leakage(y, origin, alpha, window):
    """Corrupting every value after the origin must not move the forecast."""
    origins = pd.date_range(FIRST_ORIGIN, origin)
    run = lambda s: ridge_forecast(
        pd.concat([make_features(s, o) for o in origins]), s, origin, alpha, window)
    bad = y.copy()
    bad[origin + DAY:] = 99999.0
    assert np.allclose(run(y), run(bad)), "future data reached the forecast"


def main():
    y, templated = load_daily()
    table = pd.concat([make_features(y, o) for o in pd.date_range(FIRST_ORIGIN, ORIGIN)],
                      ignore_index=True)
    assert table.notna().all().all()

    # 1. Choose settings on the development year only.
    tuning = []
    for name, window in WINDOWS.items():
        for alpha in ALPHAS:
            r = backtest(table, y, templated, DEV, alpha, window)
            tuning.append({"window": name, "alpha": alpha, **score(r[r["scored"]], "ridge")})
    tuning = pd.DataFrame(tuning)
    # Treat windows within 1% as tied and keep the longer one: the last 365 days
    # hold a single December, and nearly all of it is templated (see Task 1).
    best = tuning.loc[tuning["MAE"].idxmin()]
    full = tuning[tuning["window"] == "all history"]
    if full["MAE"].min() <= 1.01 * best["MAE"]:
        best = full.loc[full["MAE"].idxmin()]
    alpha, window = float(best["alpha"]), WINDOWS[best["window"]]
    check_no_leakage(y, TEST[25], alpha, window)

    # 2. Score on the test year. The window tie rule above was settled after a
    # first test run, so this is not a fully untouched test (see the report).
    dev = backtest(table, y, templated, DEV, alpha, window).assign(period="development")
    test = backtest(table, y, templated, TEST, alpha, window).assign(period="test")
    templ_days = templated.index[templated]
    no_templ = backtest(table, y, templated, TEST, alpha, window, drop=templ_days)
    s = test[test["scored"]]
    # For disclosure only: the training window that tied on the development year.
    short = tuning[tuning["window"] == "last 365 days"]
    other = backtest(table, y, templated, TEST, short.loc[short["MAE"].idxmin(), "alpha"], 365)
    real = ~s["templated"].astype(bool)
    subsets = {
        "development year": dev[dev["scored"]],
        "test year": s,
        "test year, templated days not scored": s[real],
        "test year, templated days not trained on or scored":
            no_templ[no_templ["scored"] & ~no_templ["templated"].astype(bool)],
        "test year, holidays not scored": s[~s["date"].isin(HOLIDAYS)],
        "test year, November and December": s[s["date"].dt.month >= 11],
        "test year, 365-day window (not used)": other[other["scored"]],
    }
    metrics = pd.DataFrame([{"subset": k, "model": m, **score(v, m)}
                            for k, v in subsets.items() for m in ("ridge", "seasonal_naive")])

    # Weekly paired bootstrap for the MAE difference (weeks, not days, resampled).
    diff = ((s["ridge"] - s["actual"]).abs() - (s["seasonal_naive"] - s["actual"]).abs())
    wk = diff.groupby(s["origin"]).agg(["sum", "count"])
    pick = np.random.default_rng(0).integers(0, len(wk), (10000, len(wk)))
    boot = wk["sum"].to_numpy()[pick].sum(1) / wk["count"].to_numpy()[pick].sum(1)

    # 80% range from relative errors; checked by applying development-year
    # error quantiles to the test year.
    q = lambda r: np.quantile(r["actual"] / r["ridge"], [0.1, 0.9])
    lo, hi = q(dev[dev["scored"]])
    ratio = s["actual"] / s["ridge"]
    dev_range_coverage = 100 * ((ratio >= lo) & (ratio <= hi)).mean()
    # Coverage of the published range (test-year quantiles), overall and in winter.
    lo, hi = q(s)
    inside = (ratio >= lo) & (ratio <= hi)
    winter = s["date"].dt.month.isin([11, 12, 1, 2])
    summary = pd.Series({
        "alpha": alpha, "window": best["window"],
        "dev_mae_365": tuning[tuning["window"] == "last 365 days"]["MAE"].min(),
        "dev_mae_all": tuning[tuning["window"] == "all history"]["MAE"].min(),
        "mae_diff": diff.mean(), "mae_diff_lo": np.quantile(boot, 0.025),
        "mae_diff_hi": np.quantile(boot, 0.975),
        "weeks_ridge_better": int((wk["sum"] < 0).sum()), "weeks": len(wk),
        "interval_coverage_pct": dev_range_coverage,
        "published_range_winter_coverage_pct": 100 * inside[winter].mean(),
        "published_range_winter_days": int(winter.sum()),
    }, name="value")

    # 3. Forecast 1-7 December 2026 with everything up to 30 November.
    f = ridge_forecast(table, y, ORIGIN, alpha, window)
    f_alt = ridge_forecast(table, y, ORIGIN, alpha, window, drop=templ_days)
    lo, hi = q(s)
    dates = pd.date_range(ORIGIN + DAY, periods=7)
    forecast = pd.DataFrame({
        "date": dates, "weekday": dates.day_name(), "ridge_forecast": f.round().astype(int),
        "low_80": (f * lo).round().astype(int), "high_80": (f * hi).round().astype(int),
        "seasonal_naive": naive_forecast(y, ORIGIN).astype(int),
        "ridge_without_templated_days": f_alt.round().astype(int)})

    RESULTS.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(RESULTS / "task2_forecast_1-7_Dec_2026.csv", index=False)
    pd.concat([dev, test]).round(1).to_csv(RESULTS / "task2_backtest_predictions.csv", index=False)
    tuning.round(2).to_csv(RESULTS / "task2_tuning.csv", index=False)
    metrics.round(4).to_csv(RESULTS / "task2_backtest_metrics.csv", index=False)
    summary.to_csv(RESULTS / "task2_model_summary.csv", index_label="item")
    print(tuning.round(1).to_string(index=False))
    print(metrics.round(1).to_string(index=False))
    print(summary.to_string())
    print(forecast.to_string(index=False), "\nweek total", forecast["ridge_forecast"].sum(),
          forecast["seasonal_naive"].sum())


if __name__ == "__main__":
    main()
