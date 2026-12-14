"""Task 1: compute the insights, draw the figures and build the PDF report.

Run:  python src/task1_report.py
Averages, percentages and test errors in the text are computed here from the
cleaned data. Dates, gap descriptions and a few fixed counts (such as the 15
blank cells) are typed into the text, so check them if the data changes.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from data_prep import ROOT, WEEKS, backtest_imputation, clean

FIG = ROOT / "reports" / "figures"
PDF = ROOT / "reports" / "Task1_Data_Insights_Report.pdf"
MARGIN = 1.7 * cm
FRAME_PAD = 6                              # points ReportLab adds inside each margin
TEXT_LEFT = MARGIN + FRAME_PAD             # where paragraph text starts
TEXT_WIDTH = A4[0] - 2 * TEXT_LEFT         # tables and charts use this width too
PREPARED_BY = "Prepared by Madhushri J."      # footer on every page of both reports
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
YEAR_COLORS = {2023: "#b9d3f2", 2024: "#7fb0ea", 2025: "#257de0", 2026: "#0d3b73"}

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 8, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.titlesize": 9,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 220,
})


def fig_rhythm_growth(df, daily):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.3, 2.45))
    h = df[(df["status"] == "observed") & ~df["templated"]]
    prof = h.groupby([h.index.dayofweek >= 5, h.index.hour])["total"].mean().unstack(0)
    a.plot(prof[False], color=BLUE, lw=2)
    a.plot(prof[True], color=ORANGE, lw=2)
    a.text(8.5, prof[False].max() * 0.93, "Weekday", color=INK, ha="left")
    a.text(11.2, prof[True].max() + 22, "Weekend", color=INK, ha="left")
    a.set(title="A. Average crossings by hour", xlabel="Hour of day",
          xticks=range(0, 24, 4), xlim=(0, 23), ylim=(0, None))
    m = daily.groupby([daily.index.month, daily.index.year]).mean().unstack()
    for y, c in YEAR_COLORS.items():
        b.plot(m[y], color=c, lw=2, label=str(y))
    b.set(title="B. Average daily crossings by month", xticks=range(1, 13), ylim=(0, 6200))
    b.set_xticklabels("JFMAMJJASOND")
    b.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    b.legend(frameon=False, ncol=4, loc="upper center", handlelength=1.1,
             columnspacing=1, fontsize=7.5)
    fig.tight_layout(w_pad=2)
    fig.savefig(FIG / "task1_rhythm_and_growth.png")
    plt.close(fig)


def west_share_7d(df):
    """West sidewalk share of observed crossings, 7-day rolling, in percent."""
    ok = df[df["status"] == "observed"]
    d = ok[["west", "total"]].resample("D").sum()
    return 100 * d["west"].rolling(7).sum() / d["total"].rolling(7).sum()


def fig_sensor(df):
    share = west_share_7d(df)["2025-01-01":]
    fig, ax = plt.subplots(figsize=(7.3, 1.95))
    t = df["templated"].resample("D").max()
    days = t.index[t]
    block = (pd.Series(days).diff() != pd.Timedelta(days=1)).cumsum().to_numpy()
    for _, g in pd.Series(days).groupby(block):
        ax.axvspan(g.min(), g.max() + pd.Timedelta(days=1), color="#d9d9d9", lw=0)
    out = df.index[df["status"] == "outage"]
    ax.axvspan(out.min(), out.max(), color="#f3b4a0", lw=0)
    ax.plot(share, color=BLUE, lw=2)
    ax.text(pd.Timestamp("2025-07-24"), 63, "Break 1: 1 Jul 2025")
    ax.text(pd.Timestamp("2026-01-22"), 63, "Break 2: 17 Jan 2026")
    ax.text(pd.Timestamp("2026-11-09"), 63, "Outage", ha="right")
    ax.text(pd.Timestamp("2025-12-18"), 4, "Grey = templated hours", ha="center", color=MUTED)
    ax.set(title="C. West sidewalk share of crossings, 7-day rolling (%)", ylim=(0, 75),
           xlim=(share.index[0], share.index[-1]))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
    fig.tight_layout()
    fig.savefig(FIG / "task1_sensor_breaks.png")
    plt.close(fig)


def facts(df, daily):
    f = {}
    jn = daily[daily.index.month <= 11]
    y = jn.groupby(jn.index.year).mean()
    f["year"], f["yoy"] = y, 100 * y.pct_change()
    f["h1"] = 100 * (daily["2025-01-01":"2025-06-30"].mean()
                     / daily["2024-01-01":"2024-06-30"].mean() - 1)
    f["late"] = 100 * (daily["2026-07-01":"2026-11-30"].mean()
                       / daily["2025-07-01":"2025-11-30"].mean() - 1)
    wk = daily.index.dayofweek < 5
    f["wd"], f["we"] = daily[wk].mean(), daily[~wk].mean()
    m = daily[:"2025-12-31"].groupby(daily[:"2025-12-31"].index.month).mean()
    f["jul"], f["dec"] = m[7], m[12]
    ok = df[df["status"] == "observed"]
    sh = lambda a, b: 100 * ok.loc[a:b, "west"].sum() / ok.loc[a:b, "total"].sum()
    f["s1"] = sh("2025-01-01", "2025-06-30")
    f["s2"] = sh("2025-07-01", "2026-01-16 23:00")
    f["s3"] = sh("2026-01-17", "2026-11-30")
    since = west_share_7d(df)["2026-01-23":]     # first 7-day window wholly after break 2
    f["s3_range"] = (since.min(), since.max())
    n = ok[ok.index.hour.isin([1, 2, 3, 4])]["east"]
    f["n1"], f["n2"] = n["2025-01-17":"2025-06-30"].mean(), n["2026-01-17":].mean()
    # Weeks before only: for 2026 the data ends before any later Thursday, and
    # every year must be measured the same way.
    tg = []
    for d in ("2023-11-23", "2024-11-28", "2025-11-27", "2026-11-26"):
        d = pd.Timestamp(d)
        near = [d + pd.Timedelta(weeks=k) for k in (-3, -2, -1)]
        tg.append(100 * (1 - daily[d] / daily[near].median()))
    f["tg"] = (min(tg), max(tg))
    f["tg26"] = daily["2026-11-26"]
    f["templ"] = int(df["templated"].resample("D").max().sum())
    f["filled"] = df.loc[df["status"] == "outage", "total"].sum()
    # 2026 growth if days containing filled-in hours are left out.
    filled = df["status"].isin(["blank", "outage"])
    real = jn[~filled.resample("D").max().reindex(jn.index)]
    f["g26_real"] = 100 * real.groupby(real.index.year).mean().pct_change()[2026]
    # Reference values actually available for each hour of the outage.
    known = df["total"].mask(filled)
    gap = df.index[df["status"] == "outage"]
    refs = sum(known.reindex(gap + pd.Timedelta(weeks=sign * k)).notna().to_numpy().astype(int)
               for k in WEEKS for sign in (-1, 1))
    f["refs"] = (refs.min(), refs.max())
    for a, b in (("2025-07-02", "2025-07-09"),):   # claim made in the text
        assert (df.loc[a, ["total", "west", "east"]].to_numpy()
                == df.loc[b, ["total", "west", "east"]].to_numpy()).all()
    return f


def build_pdf(df, f, bt):
    base = ParagraphStyle("b", fontName="Helvetica", fontSize=9, leading=11.8,
                          textColor=INK, spaceAfter=4)
    h1 = ParagraphStyle("h1", base, fontName="Helvetica-Bold", fontSize=15, leading=18)
    h2 = ParagraphStyle("h2", base, fontName="Helvetica-Bold", fontSize=10.5,
                        leading=13, spaceBefore=5, spaceAfter=3)
    sub = ParagraphStyle("s", base, textColor=MUTED, fontSize=8.5)
    bul = ParagraphStyle("bu", base, leftIndent=10, bulletIndent=1, spaceAfter=2.5)
    cell = ParagraphStyle("c", base, fontSize=8, leading=9.8, spaceAfter=0)
    head = ParagraphStyle("ch", cell, fontName="Helvetica-Bold")
    P = Paragraph
    n = df["status"].value_counts()

    def table(rows, shares):
        widths = [TEXT_WIDTH * x / sum(shares) for x in shares]
        t = Table([[P(str(c), head if i == 0 else cell) for c in r]
                   for i, r in enumerate(rows)], colWidths=widths)
        t.setStyle(TableStyle([
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(MUTED)),
            ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
            ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (-1, 0), (-1, -1), 0)]))
        return t

    def image(name):
        i = Image(str(FIG / name))
        i.drawHeight, i.drawWidth = TEXT_WIDTH * i.imageHeight / i.imageWidth, TEXT_WIDTH
        return i

    y, g = f["year"], f["yoy"]
    s = [
        P("Fremont Bridge bicycle counter: data insights", h1),
        P(f"Task 1 report. Hourly counts, 1 January 2023 to 30 November 2026 "
          f"({len(df):,} hours). Source: City of Seattle open data.", sub),
        P("Summary", h2),
        P(f"<b>The bridge is a commuter route.</b> Weekdays average {f['wd']:,.0f} crossings "
          f"against {f['we']:,.0f} at weekends, with sharp peaks at 08:00 and 17:00.", bul, "•"),
        P(f"<b>Recorded traffic is rising,</b> up {g[2026]:.0f}% in January to November 2026 on the "
          "same months of 2025, but the counter changed during that time, so not all of "
          "the rise can be credited to riders.", bul, "•"),
        P("<b>The counter is the main risk in this dataset.</b> It has a five-day outage recorded as "
          f"zeros, two abrupt changes in behaviour, and {f['templ']} days whose hourly values "
          "appear to be estimated.", bul, "•"),

        P("1. Missing values: what was found and how it was treated", h2),
        P("The file has one row for every hour and no duplicate timestamps, but its rows are not in date "
          "order, so it was sorted first. Only 15 cells are blank. The larger gap is hidden: the counter "
          "reports 0 for every hour from 13 November to midday on 18 November 2026, although no other run "
          "of zeros in the period comes close to a full day.", base),
        table([
            ["Gap", "Hours", "Treatment", "Why"],
            ["Clock change, 02:00 in March (one per year)", n["dst"], "Set to 0",
             "The hour does not exist, so no crossings were lost."],
            ["Blank cells, 18 Apr 2023, 00:00 to 10:00", n["blank"], "Imputed",
             "Includes the morning peak; the daily total would be far too low."],
            ["False zeros, 12 Nov 23:00 to 18 Nov 12:00, 2026", n["outage"], "Set to missing, then imputed",
             "Counter failure. The first hour is included because it was only partly recorded (2&nbsp;crossings)."],
        ], [6.6, 1.2, 4.0, 5.4]),
        Spacer(1, 5),
        P("<b>Imputation method.</b> Each missing hour takes the median of the same weekday and hour in the "
          "four weeks before and after it. This keeps the weekday and rush-hour pattern, and the median "
          "resists holidays and storms in the reference weeks. To test it, 200 random "
          "134-hour blocks of real data were hidden and refilled:", base),
        table([["Method", "Mean absolute error (crossings per hour)", "Average error in block total"]]
              + [[k, f"{r.mae:.0f}", f"{r.ape:.0f}%"] for k, r in bt.iterrows()],
              [6.6, 5.9, 4.7]),
        Spacer(1, 5),
        P(f"The outage was filled with about {f['filled']:,.0f} crossings. These are estimates: in the test, block "
          f"totals were off by {bt.loc['Seasonal median (used)', 'ape']:.0f}% on average. The real "
          f"fill had only {f['refs'][0]} or {f['refs'][1]} reference values per hour instead of 8, because the data ends on 30 November, so its "
          "error may be larger. Every filled hour is flagged in the cleaned file.", base),

        KeepTogether([
            P("2. Riders follow the working day and the season", h2),
            image("task1_rhythm_and_growth.png"), Spacer(1, 4)]),
        P("<b>Daily rhythm (A).</b> Weekdays have two commuting peaks, while weekends have a single "
          "broad afternoon peak. Weekday and weekend need separate treatment in any forecast.", bul, "•"),
        P(f"<b>Season (B).</b> Across 2023 to 2025, July averaged {f['jul']:,.0f} crossings a day and December "
          f"{f['dec']:,.0f}, a ratio of {f['jul'] / f['dec']:.1f} to 1.", bul, "•"),
        P(f"<b>Holidays.</b> Thanksgiving runs {f['tg'][0]:.0f}% to {f['tg'][1]:.0f}% below the median of the three Thursdays before it. "
          f"In 2026 it fell on 26 November ({f['tg26']:,.0f} crossings), inside the last week of data.", bul, "•"),

        KeepTogether([
            P("3. Growth is real in part, but the size is uncertain", h2),
            P(f"Average daily crossings for January to November were {y[2023]:,.0f} in 2023, {y[2024]:,.0f} in 2024 "
              f"({g[2024]:+.0f}%), {y[2025]:,.0f} in 2025 ({g[2025]:+.0f}%) and {y[2026]:,.0f} in 2026 "
              f"({g[2026]:+.0f}%). The cleanest evidence of real growth is the first half of 2025, up {f['h1']:.0f}% on "
              "a year earlier, because it comes before the counter changes described next. The 2026 figure "
              "compares periods in which the counter behaved differently, so it should be quoted with care. These averages include "
              f"the filled-in days; without them the 2026 rise is {f['g26_real']:.1f}% instead of {g[2026]:.1f}%.", base)]),

        KeepTogether([
            P("4. The counter changed twice, and some hours look estimated", h2),
            image("task1_sensor_breaks.png"), Spacer(1, 4)]),
        P(f"<b>Two overnight breaks (C).</b> The west sidewalk carried {f['s1']:.0f}% of crossings in the first half "
          f"of 2025, {f['s2']:.0f}% from 1 July, and an average of {f['s3']:.0f}% from 17 January 2026. "
          f"That last share was not constant: its 7-day value ranged from {f['s3_range'][0]:.0f}% to {f['s3_range'][1]:.0f}%, with lows from late "
          "February to mid-March and in late November. Riders do not change sides in "
          "one day, so a sensor, configuration or path change is more likely. Since the second break, the east "
          f"sidewalk has averaged {f['n2']:.1f} crossings an hour between 01:00 and 04:59, against {f['n1']:.1f} in "
          "the first half of 2025. Some of these may be false detections.", bul, "•"),
        P(f"<b>Templated hours.</b> On {f['templ']} days (1 to 19 July 2025, and 21 November 2025 to 15 January 2026) "
          "the hourly pattern is the previous week's pattern rescaled to a new daily total, with far less variation "
          "than real counts can have. All 24 hours of 9 July 2025 are identical to 2 July. The daily totals still "
          "vary plausibly, so they were kept, but the days are flagged.", bul, "•"),
        P("The data alone cannot confirm the cause of either pattern. The City's maintenance records "
          "would be the way to check.", base),

        P("5. What this means for the forecast", h2),
        P("Treat the outage as missing. It ends less than two weeks before the forecast starts, so raw zeros would pull "
          "predictions down, and the filled-in values are estimates that use later weeks.", bul, "•"),
        P("Model changes relative to the recent level, because the level and the counter both changed.", bul, "•"),
        P("Expect the \"same weekday last week\" baseline to be too low for Thursday 3 December, as it copies "
          "Thanksgiving. Models should be compared over many past weeks, not one.", bul, "•"),
        P("Leave templated days out when learning hourly patterns. Weather is not in this file, "
          "and probably explains part of the remaining day-to-day variation.", bul, "•"),
    ]

    def footer(c, d):
        c.setFont("Helvetica", 7.5)
        c.setFillColor(colors.HexColor(MUTED))
        c.drawString(TEXT_LEFT, 0.8 * cm, PREPARED_BY)
        c.drawRightString(TEXT_LEFT + TEXT_WIDTH, 0.8 * cm, f"Page {d.page}")

    SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                      topMargin=1.3 * cm, bottomMargin=1.3 * cm,
                      title="Fremont Bridge bicycle counter: data insights",
                      ).build(s, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    df = clean()
    daily = df["total"].resample("D").sum()
    fig_rhythm_growth(df, daily)
    fig_sensor(df)
    f = facts(df, daily)
    for k, v in f.items():
        print(k, v if not hasattr(v, "to_dict") else v.round(1).to_dict())
    build_pdf(df, f, backtest_imputation())
    print("saved", PDF.relative_to(ROOT))
