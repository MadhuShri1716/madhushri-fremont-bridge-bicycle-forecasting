"""Task 2: draw the figures and build the PDF from the saved results.

Run after task2_forecast.py:  python src/task2_report.py
Forecasts, metrics and test results in the text are read from the CSV files in
reports/results/. Dates and a few fixed counts (such as the 75 templated days
and 52 test weeks) are typed into the text, so check them if the data changes.
"""
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from data_prep import ROOT
# Shared look and page geometry; importing this also sets the chart style.
from task1_report import (BLUE, GRID, INK, MARGIN, MUTED, ORANGE, PREPARED_BY,
                          TEXT_LEFT, TEXT_WIDTH)
from task2_forecast import RESULTS, load_daily

OUT, FIG = ROOT / "reports", ROOT / "reports" / "figures"
PDF = OUT / "Task2_Forecast_Report.pdf"
NAIVE = "seasonal_naive"


def load_results():
    fc = pd.read_csv(RESULTS / "task2_forecast_1-7_Dec_2026.csv", parse_dates=["date"])
    bt = pd.read_csv(RESULTS / "task2_backtest_predictions.csv", parse_dates=["date", "origin"])
    m = pd.read_csv(RESULTS / "task2_backtest_metrics.csv").set_index(["subset", "model"])
    s = pd.read_csv(RESULTS / "task2_model_summary.csv", index_col="item")["value"]
    return fc, bt, m, s


def fig_forecast(fc):
    y, _ = load_daily()
    y = y["2026-10-13":]
    fig, ax = plt.subplots(figsize=(7.3, 2.25))
    gap = y.index[y.isna()]
    ax.axvspan(gap.min(), gap.max(), color="#e4e4e4", lw=0)
    ax.text(gap[len(gap) // 2], 250, "Outage", ha="center", color=MUTED)
    ax.plot(y, color=MUTED, lw=1.6, label="Observed")
    ax.fill_between(fc["date"], fc["low_80"], fc["high_80"], color=BLUE, alpha=0.18, lw=0,
                    label="Ridge 80% range")
    ax.plot(fc["date"], fc["ridge_forecast"], color=BLUE, lw=2, marker="o", ms=4, label="Ridge")
    ax.plot(fc["date"], fc[NAIVE], color=ORANGE, lw=2, marker="s", ms=4, label="Seasonal naive")
    ax.annotate("Thanksgiving", (pd.Timestamp("2026-11-26"), 765), xytext=(-8, -2),
                textcoords="offset points", ha="right", color=MUTED)
    ax.set(title="A. Daily crossings and the forecast for 1 to 7 December 2026", ylim=(0, 5600),
           xlim=(y.index[0], fc["date"].max() + pd.Timedelta(hours=12)))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.xaxis.set_major_formatter(DateFormatter("%d %b"))
    ax.legend(frameon=False, ncol=4, loc="upper center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "task2_forecast.png")
    plt.close(fig)


def fig_backtest(bt):
    t = bt[(bt["period"] == "test") & bt["scored"]]
    mae = pd.DataFrame({k: (t[k] - t["actual"]).abs().groupby(t["origin"]).mean()
                        for k in ("ridge", NAIVE)})
    mae = mae.reindex(pd.date_range(mae.index.min(), mae.index.max(), freq="7D"))
    fig, ax = plt.subplots(figsize=(7.3, 1.9))
    ax.plot(mae[NAIVE], color=ORANGE, lw=1.8, marker="s", ms=3, label="Seasonal naive")
    ax.plot(mae["ridge"], color=BLUE, lw=1.8, marker="o", ms=3, label="Ridge")
    ax.set(title="B. Test-year error by forecast week (MAE, crossings per day)",
           ylim=(0, 2100),
           xlim=(mae.index[0] - pd.Timedelta(days=4), mae.index[-1] + pd.Timedelta(days=4)))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.xaxis.set_major_formatter(DateFormatter("%b %Y"))
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "task2_backtest.png")
    plt.close(fig)


def build_pdf(fc, bt, m, s):
    base = ParagraphStyle("b", fontName="Helvetica", fontSize=9, leading=11.7,
                          textColor=INK, spaceAfter=4)
    h1 = ParagraphStyle("h1", base, fontName="Helvetica-Bold", fontSize=15, leading=18)
    h2 = ParagraphStyle("h2", base, fontName="Helvetica-Bold", fontSize=10.5, leading=13,
                        spaceBefore=5, spaceAfter=3)
    sub = ParagraphStyle("s", base, textColor=MUTED, fontSize=8.5)
    bul = ParagraphStyle("bu", base, leftIndent=10, bulletIndent=1, spaceAfter=2.5)
    cell = ParagraphStyle("c", base, fontSize=8, leading=9.8, spaceAfter=0)
    head = ParagraphStyle("ch", cell, fontName="Helvetica-Bold")
    P = Paragraph

    def table(rows, shares):
        widths = [TEXT_WIDTH * x / sum(shares) for x in shares]
        t = Table([[P(str(c), head if i == 0 else cell) for c in r]
                   for i, r in enumerate(rows)], colWidths=widths)
        t.setStyle(TableStyle([
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(MUTED)),
            ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
            ("TOPPADDING", (0, 0), (-1, -1), 1.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
            ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (-1, 0), (-1, -1), 0)]))
        return t

    def image(name):
        i = Image(str(FIG / name))
        i.drawHeight, i.drawWidth = TEXT_WIDTH * i.imageHeight / i.imageWidth, TEXT_WIDTH
        return i

    n = s.drop("window").astype(float)
    mae = lambda k, model="ridge": m.loc[(k, model), "MAE"]
    wape = lambda k, model="ridge": m.loc[(k, model), "WAPE_pct"]
    T = "test year"
    cut = 100 * (1 - mae(T) / mae(T, NAIVE))
    row = lambda label, k: [label, int(m.loc[(k, "ridge"), "days"]), f"{mae(k):,.0f}",
                            f"{mae(k, NAIVE):,.0f}", f"{wape(k):.1f}%", f"{wape(k, NAIVE):.1f}%"]
    templ_shift = (100 * (fc["ridge_without_templated_days"] / fc["ridge_forecast"] - 1)).abs().max()
    thu = fc[fc["weekday"] == "Thursday"].iloc[0]
    y, _ = load_daily()
    last = bt[bt["origin"] == bt["origin"].max()]
    over = int((last["ridge"] > last["actual"]).sum())
    assert n["mae_diff_hi"] < 0      # the text says the gain is clear of zero

    story = [
        P("Fremont Bridge bicycle counter: forecast for 1 to 7 December 2026", h1),
        P("Task 2 report. Daily crossings, both sidewalks combined, using only the Total column up to "
          "30 November 2026.", sub),
        P("Summary", h2),
        P(f"A Ridge Regression model predicts <b>{fc['ridge_forecast'].sum():,} crossings</b> over the seven days. "
          f"Over a year of past weeks its average error was <b>{mae(T):,.0f} crossings a day, {cut:.0f}% lower than "
          f"the seasonal naive baseline</b> ({mae(T, NAIVE):,.0f}). The baseline gives {fc[NAIVE].sum():,} for this week, "
          "mainly because it copies the Thanksgiving week.", base),

        P("1. The forecast", h2),
        table([["Date (2026)", "Ridge forecast", "80% range", "Seasonal naive"]]
              + [[f"{r.weekday} {r.date.day} December", f"<b>{r.ridge_forecast:,}</b>",
                  f"{r.low_80:,} to {r.high_80:,}", f"{r.seasonal_naive:,}"] for r in fc.itertuples()],
              [5.4, 4.0, 4.4, 3.8]),
        Spacer(1, 4),
        image("task2_forecast.png"),
        P(f"The largest gap is on Thursday 3 December: the baseline repeats Thanksgiving ({thu[NAIVE]:,}), "
          f"while Ridge predicts {thu['ridge_forecast']:,}. Ordinary Thursdays in November 2026 were higher "
          f"({y['2026-11-05']:,.0f} on the 5th and {y['2026-11-19']:,.0f} on the 19th), and traffic normally falls into December.", base),

        P("2. The model", h2),
        P("Ridge is linear regression with a penalty that keeps coefficients small. That suits this problem: there are "
          "fewer than 1,500 days of data, and the lag features are strongly correlated with each other. The model predicts the "
          "<b>log of daily crossings relative to the average of the last 28 days</b>. Working relative to the recent "
          "level lets it follow growth instead of returning to older, lower counts. Features:", base),
        P("<b>Recent level:</b> averages of the last 7 and 56 days, compared with the last 28.", bul, "•"),
        P("<b>Same weekday:</b> last week, and the averages of the last 4 and 8 weeks. If last week's day was a holiday or "
          "missing, the 8-week average replaces it. This applies to 3 and 4 December, because 26 and 27 November were Thanksgiving and the day after.", bul, "•"),
        P("<b>Calendar:</b> weekday, weekend, US federal holidays and the day after Thanksgiving, time of year "
          "(sine and cosine terms), and days ahead (1 to 7).", bul, "•"),
        P("Holidays are left out of the lag averages, so Thanksgiving does not pull down the December forecast.", base),

        P("3. Back-test design", h2),
        P("<b>Rolling origin.</b> The model was refitted at 52 successive Mondays, each time forecasting the next seven days "
          "(Tuesday to Monday, as in the real task). Test forecasts cover 2 December 2025 to 30 November 2026.", bul, "•"),
        P("<b>No leakage.</b> Each forecast uses only days up to its origin. For a sample week, an automated check replaces all "
          "later values with false ones and confirms that the forecast does not change.", bul, "•"),
        P(f"<b>Settings chosen earlier.</b> Penalty strength ({n['alpha']:,.0f}) and training window were chosen on the 52 weeks before the "
          f"test year. All history and the last 365 days tied there (MAE {n['dev_mae_all']:.1f} and "
          f"{n['dev_mae_365']:.1f}). All history was used, because the last 365 days contain only one December and "
          "most of it looks estimated.", bul, "•"),
        P("<b>Metrics.</b> MAE is the main metric: it reads directly as crossings per day and is not dominated by a few "
          "extreme days. WAPE (total error as a share of total crossings) allows comparison between busy and quiet "
          "periods. MAPE was avoided because it overweights very quiet days.", bul, "•"),

        PageBreak(),
        P("4. Results", h2),
        table([["Scored days", "Days", "Ridge MAE", "Naive MAE", "Ridge WAPE", "Naive WAPE"],
               row("<b>Test year (headline)</b>", T),
               row("Test year, without templated days", "test year, templated days not scored"),
               row("Test year, without holidays", "test year, holidays not scored"),
               row("Test year, November and December only", "test year, November and December"),
               row("Development year (used for tuning)", "development year")],
              [6.6, 1.6, 2.3, 2.3, 2.4, 2.4]),
        Spacer(1, 4),
        image("task2_backtest.png"),
        P(f"Ridge had the lower error in {n['weeks_ridge_better']:.0f} of {n['weeks']:.0f} scored weeks. Resampling whole weeks puts the "
          f"average improvement between {-n['mae_diff_hi']:,.0f} and {-n['mae_diff_lo']:,.0f} crossings a day (95% interval), so "
          "it is unlikely to be chance. Both models do worst in weeks when traffic changes suddenly. The gap in chart B is the "
          "outage, and the week before it was scored on only two days.", base),

        P("5. Data problems and how they were handled", h2),
        P("<b>Outage, 12 to 18 November 2026.</b> These days, and 18 April 2023, contain hours filled in during Task 1 "
          "using later weeks. They were treated as missing here: never used as inputs, training targets or "
          "scored days. Days whose baseline value fell in the outage were also not scored, so both "
          "models are compared on the same days.", bul, "•"),
        P("<b>Templated days.</b> Task 1 found 75 days with estimated-looking hourly patterns. Their daily totals vary "
          "plausibly, so they were kept. Removing them from training changes no daily forecast by more than "
          f"{templ_shift:.1f}%. Sidewalk counts were used only to flag these days, never as model inputs.", bul, "•"),

        P("6. Limitations", h2),
        P("<b>No weather.</b> Rain or cold can move a day far from the forecast.", bul, "•"),
        P("<b>The 80% range may be too narrow for winter.</b> It comes from errors across the whole test year, but covered only "
          f"{n['published_range_winter_coverage_pct']:.0f}% of the {n['published_range_winter_days']:.0f} scored days from November to February. "
          f"As a separate check, a range built from development-year errors covered {n['interval_coverage_pct']:.0f}% of all test days.", bul, "•"),
        P(f"<b>The forecast may be high.</b> In the latest test week (24 to 30 November 2026), which includes Thanksgiving, "
          f"Ridge over-predicted {over} of 7 days.", bul, "•"),
        P("<b>All holidays share one effect,</b> so the model is weak on individual holidays. None falls in 1 to 7 December.",
          bul, "•"),
        P("<b>The counter changed in July 2025 and January 2026.</b> The model adapts to the new level within weeks, but "
          "cannot tell counter changes from real growth.", bul, "•"),
        P("<b>The test year is not fully untouched.</b> Ridge was shortlisted in an informal trial on largely the same weeks (that code is not included), and the window "
          "tie was settled after a first test run (the 365-day window scored "
          f"{mae('test year, 365-day window (not used)'):,.0f}). True error may be slightly higher than reported.", bul, "•"),
    ]

    def footer(c, d):
        c.setFont("Helvetica", 7.5)
        c.setFillColor(colors.HexColor(MUTED))
        c.drawString(TEXT_LEFT, 0.8 * cm, PREPARED_BY)
        c.drawRightString(TEXT_LEFT + TEXT_WIDTH, 0.8 * cm, f"Page {d.page}")

    SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                      topMargin=1.3 * cm, bottomMargin=1.3 * cm,
                      title="Fremont Bridge bicycle counter: forecast for 1 to 7 December 2026",
                      ).build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fc, bt, m, s = load_results()
    fig_forecast(fc)
    fig_backtest(bt)
    build_pdf(fc, bt, m, s)
    print("saved", PDF.relative_to(ROOT))
