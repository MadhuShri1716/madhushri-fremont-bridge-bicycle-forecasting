"""Optional stretch task: charts and PDF for the hourly forecast.

Run after hourly_stretch_forecast.py:  python src/hourly_stretch_report.py
Forecasts, metrics and test results are read from reports/hourly_stretch/.
Dates and method descriptions are typed into the text.
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.dates import DateFormatter, DayLocator
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from data_prep import ROOT
from hourly_stretch_forecast import OUT
from task1_report import (BLUE, GRID, INK, MARGIN, MUTED, ORANGE, PREPARED_BY,
                          TEXT_LEFT, TEXT_WIDTH)       # also sets the chart style

PDF = OUT / "Hourly_Stretch_Report.pdf"
NAIVE = "seasonal_naive"


def fig_forecast(fc):
    fig, ax = plt.subplots(figsize=(7.3, 2.3))
    ax.fill_between(fc["time"], fc["low_80"], fc["high_80"], color=BLUE, alpha=0.18, lw=0,
                    label="80% range")
    ax.plot(fc["time"], fc[NAIVE], color=ORANGE, lw=1.3, label="Seasonal naive")
    ax.plot(fc["time"], fc["forecast"], color=BLUE, lw=1.8, label="Hourly model")
    ax.set(title="A. Hourly forecast for 1 to 7 December 2026 (crossings per hour)",
           xlim=(fc["time"].min(), fc["time"].max()), ylim=(0, 590))
    ax.xaxis.set_major_locator(DayLocator())
    ax.xaxis.set_major_formatter(DateFormatter("%a %d"))
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "hourly_forecast.png")
    plt.close(fig)


def fig_error_by_hour(bt):
    t = bt[(bt["period"] == "test") & bt["scored"]]
    hour = t["time"].dt.hour
    fig, ax = plt.subplots(figsize=(7.3, 1.9))
    for k, c, mk, label in ((NAIVE, ORANGE, "s", "Seasonal naive"), ("model", BLUE, "o", "Hourly model")):
        ax.plot((t[k] - t["actual"]).abs().groupby(hour).mean(), color=c, lw=1.8, marker=mk, ms=3,
                label=label)
    ax.set(title="B. Test-year error by hour of day (MAE, crossings per hour)", xlabel="Hour of day",
           xticks=range(0, 24, 4), xlim=(-0.5, 23.5), ylim=(0, None))
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "hourly_error_by_hour.png")
    plt.close(fig)


def build_pdf(fc, bt, m, s):
    base = ParagraphStyle("b", fontName="Helvetica", fontSize=9, leading=11.7, textColor=INK, spaceAfter=4)
    h1 = ParagraphStyle("h1", base, fontName="Helvetica-Bold", fontSize=15, leading=18)
    h2 = ParagraphStyle("h2", base, fontName="Helvetica-Bold", fontSize=10.5, leading=13,
                        spaceBefore=5, spaceAfter=3)
    sub = ParagraphStyle("s", base, textColor=MUTED, fontSize=8.5)
    bul = ParagraphStyle("bu", base, leftIndent=10, bulletIndent=1, spaceAfter=2.5)
    cell = ParagraphStyle("c", base, fontSize=8, leading=9.8, spaceAfter=0)
    head = ParagraphStyle("ch", cell, fontName="Helvetica-Bold")
    P = Paragraph

    def table(rows, shares):
        t = Table([[P(str(c), head if i == 0 else cell) for c in r] for i, r in enumerate(rows)],
                  colWidths=[TEXT_WIDTH * x / sum(shares) for x in shares])
        t.setStyle(TableStyle([
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(MUTED)),
            ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 1.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
            ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (-1, 0), (-1, -1), 0)]))
        return t

    def image(name):
        i = Image(str(OUT / name))
        i.drawHeight, i.drawWidth = TEXT_WIDTH * i.imageHeight / i.imageWidth, TEXT_WIDTH
        return i

    v = lambda k: float(s[k])
    T, WINTER = "test year", "test year, November to February"
    mae = lambda k, who="model": m.loc[(k, who), "MAE"]
    row = lambda label, k: [label, f"{int(m.loc[(k, 'model'), 'hours']):,}", f"{mae(k):.1f}", f"{mae(k, NAIVE):.1f}",
                            f"{m.loc[(k, 'model'), 'WAPE_pct']:.1f}%", f"{m.loc[(k, NAIVE), 'WAPE_pct']:.1f}%"]
    day = fc.groupby(fc["time"].dt.normalize())
    peaks = fc.loc[day["forecast"].idxmax()]
    test = bt[bt["period"] == "test"]
    templ = int((test["comparable"] & ~test["scored"]).sum())
    gaps = int((~test["comparable"]).sum())
    december = int((test["scored"] & (test["time"].dt.month == 12)).sum())
    assert december == 0 and v("mae_diff_hi") < 0      # both are stated in the text
    assert s["grouping"] == "Mon-Thu pooled" and s["holiday_shape"] == "Sunday"

    story = [
        P("Fremont Bridge bicycle counter: hourly forecast", h1),
        P("Optional stretch task. Hourly crossings for 1 to 7 December 2026, using only the Total column up to "
          "30 November 2026.", sub),
        P("Summary", h2),
        P(f"The daily Ridge forecast from Task 2 is split into hours using the recent shape of the day. Over a year of past weeks "
          f"the average error was <b>{mae(T):.1f} crossings an hour, {100 * (1 - mae(T) / mae(T, NAIVE)):.0f}% lower than a seasonal naive "
          f"baseline</b> ({mae(T, NAIVE):.1f}) that copies the same hour and weekday from the week before. The hours add up to the "
          f"daily forecast: {fc['forecast'].sum():,} crossings for the week.", base),
        P("1. The forecast", h2),
        image("hourly_forecast.png"),
        Spacer(1, 4),
        table([["Date (2026)", "Daily total", "Busiest hour", "Forecast in that hour", "80% range", "Naive, same hour"]]
              + [[f"{r.weekday} {r.time.day} December", f"{int(day['forecast'].sum()[r.time.normalize()]):,}",
                  f"{r.time:%H:%M}", f"<b>{r.forecast}</b>", f"{r.low_80} to {r.high_80}", r.seasonal_naive]
                 for r in peaks.itertuples()], [4.2, 2.3, 2.5, 3.6, 2.7, 2.8]),
        Spacer(1, 4),
        P("All 168 hourly values are in hourly_forecast_1-7_Dec_2026.csv.", base),

        P("2. What changed from the daily approach", h2),
        table([
            ["", "Daily model (Task 2)", "Hourly model"],
            ["Method", "Ridge Regression on daily totals", "The same daily forecast, multiplied by each hour's share of the day"],
            ["New part", "None", f"Hourly profile: average shares over the last {v('weeks'):.0f} weeks of complete, measured, non-holiday days"],
            ["Weekdays", "One feature per weekday", "Monday to Thursday share one profile; Friday, Saturday and Sunday have their own; "
             "holidays use Sunday's"],
            ["Templated days", "Kept, because daily totals look plausible", "Left out of profiles and the main score, because their hours look estimated"],
            ["Partly missing days", "Whole day dropped", "Measured hours still scored; the day is not used for profiles"],
        ], [3.0, 5.6, 8.6]),
        Spacer(1, 4),
        P("This keeps one model for how many people ride and adds a simple one for when they ride. It needs few settings and "
          "guarantees that hourly and daily forecasts agree.", base),

        P("3. Back-test", h2),
        P("<b>Design.</b> The same 52 Mondays as Task 2, each followed by a 168-hour forecast from earlier data only. The test year runs "
          "from 2 December 2025 to 30 November 2026.", bul, "•"),
        P("<b>Settings.</b> Profile length (2 to 26 weeks), weekday grouping and holiday shape were chosen on the year before. "
          "The differences were small for 2 to 4 weeks; longer profiles were worse.", bul, "•"),
        P("<b>No leakage.</b> For three sample weeks, an automated check replaces all later hours with false values, rebuilds "
          "everything and confirms that the forecast does not change.", bul, "•"),

        KeepTogether([
            P("4. Results", h2),
            table([["Scored hours", "Hours", "Model MAE", "Naive MAE", "Model WAPE", "Naive WAPE"],
                   row("<b>Test year (headline)</b>", T),
                   row("Test year, 06:00 to 21:59", "test year, 06:00 to 21:59"),
                   row("Test year, 22:00 to 05:59", "test year, 22:00 to 05:59"),
                   row("Test year, November to February", WINTER),
                   row("Test year, including templated hours", "test year, including templated hours"),
                   row("Development year (used for tuning)", "development year"),
                   row("Development year, December 2024 only", "development year, December 2024")],
                  [6.2, 1.7, 2.3, 2.3, 2.5, 2.5]),
            Spacer(1, 4),
            image("hourly_error_by_hour.png"),
            Spacer(1, 4)]),
        P(f"MAE is in crossings per hour; the average scored hour had {v('mean_actual_per_hour'):.0f}. WAPE is total error as a share of total "
          f"crossings. The model was better in {v('weeks_model_better'):.0f} of {v('weeks_scored'):.0f} scored weeks, by {-v('mae_diff_hi'):.1f} to "
          f"{-v('mae_diff_lo'):.1f} crossings an hour on average (95% interval from resampling weeks). Errors are largest in the commuting "
          f"peaks. On complete days, knowing the true daily total would cut the error from {v('mae_complete_days'):.1f} to "
          f"{v('mae_if_daily_total_known'):.1f}, so both the daily total and the hourly split matter.", base),

        P("5. Missing, outage and templated hours", h2),
        P("<b>Blank, clock-change and outage hours</b> stay missing. The values filled in for Task 1 are not used, because they rely on "
          f"later weeks. In the test year, {gaps} hours were not scored because the actual or the baseline value was missing.", bul, "•"),
        P(f"<b>Templated hours</b> ({v('templated_days'):.0f} days) were found again using Total only, giving the same days as Task 1. A further "
          f"{templ:,} test hours were left out of the headline for this reason. Including them gives an MAE of "
          f"{mae('test year, including templated hours'):.1f} against {mae('test year, including templated hours', NAIVE):.1f}.", bul, "•"),

        P("6. Limitations", h2),
        P("<b>No December hour is scored in the test year,</b> because December 2025 is entirely templated. The only December scored is "
          f"2024, in the tuning year, where the model's MAE was {mae('development year, December 2024'):.1f} against "
          f"{mae('development year, December 2024', NAIVE):.1f}.", bul, "•"),
        P(f"<b>Winter is harder.</b> From November to February the model was {-m.loc[(WINTER, 'model'), 'bias_pct']:.0f}% too low overall, mostly "
          "after the counter changed in January 2026. The 80% range covered only "
          f"{v('published_range_winter_coverage_pct'):.0f}% of those hours, so it may be too narrow for December.", bul, "•"),
        P("<b>The daily model's limits carry over:</b> no weather, and one shared effect for all holidays. Overnight counts may include "
          "false detections since January 2026.", bul, "•"),
        P("<b>The test year was already used in Task 2,</b> and 2 and 3-week profiles were added after a first test run "
          "(which changed the MAE by about 0.1). True error may be slightly higher.", bul, "•"),
    ]

    def footer(c, d):
        c.setFont("Helvetica", 7.5)
        c.setFillColor(colors.HexColor(MUTED))
        c.drawString(TEXT_LEFT, 0.8 * cm, PREPARED_BY)
        c.drawRightString(TEXT_LEFT + TEXT_WIDTH, 0.8 * cm, f"Page {d.page}")

    SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                      topMargin=1.3 * cm, bottomMargin=1.3 * cm,
                      title="Fremont Bridge bicycle counter: hourly forecast",
                      ).build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    fc = pd.read_csv(OUT / "hourly_forecast_1-7_Dec_2026.csv", parse_dates=["time"])
    bt = pd.read_csv(OUT / "hourly_backtest_predictions.csv", parse_dates=["time", "origin"])
    m = pd.read_csv(OUT / "hourly_backtest_metrics.csv").set_index(["subset", "method"])
    s = pd.read_csv(OUT / "hourly_model_summary.csv", index_col="item")["value"]
    fig_forecast(fc)
    fig_error_by_hour(bt)
    build_pdf(fc, bt, m, s)
    print("saved", PDF.relative_to(ROOT))
