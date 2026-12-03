"""Figures for the Heat Quiz paper (reads generated/results.json, writes figures/*.pdf).

Usage:
    python -I plots.py <paper_dir>
"""
import datetime as dt
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

# Use Latin Modern Roman 10 (the Computer Modern look of the LaTeX document). Several optical sizes are
# installed under the same family name, so keep only the 10 pt cut.
LM_DIR = r"p:/texlive/2018/texmf-dist/fonts/opentype/public/lm/"
for _f in ("lmroman10-regular.otf", "lmroman10-bold.otf", "lmroman10-italic.otf", "lmroman10-bolditalic.otf"):
    if os.path.exists(LM_DIR + _f):
        font_manager.fontManager.addfont(LM_DIR + _f)
font_manager.fontManager.ttflist = [
    f for f in font_manager.fontManager.ttflist
    if f.name != "Latin Modern Roman" or os.path.basename(f.fname).lower().startswith("lmroman10")]

PAPER = sys.argv[1]   # optional argv[2]: data dir with grades_private.json for the exam figure
FIG = os.path.join(PAPER, "figures")
SCREENS = os.path.join(FIG, "screens")
R = json.load(open(os.path.join(PAPER, "generated", "results.json"), encoding="utf-8"))

# validated reference palette (light mode); first three slots are all-pairs safe
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
TYPE_COLOR = {"Multiple choice": BLUE, "Symbolic (keyboard)": ORANGE, "Clickable image": AQUA}
TYPE_SHORT = {"Multiple choice": "Multiple choice", "Symbolic (keyboard)": "Keyboard",
              "Clickable image": "Clickable image"}
FULL_W = 6.3

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
})


def panel(ax, letter, title=None):
    ax.set_title(f"({letter})" + (f" {title}" if title else ""), loc="left", fontsize=9, color=INK)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=160)
    plt.close(fig)
    print("wrote", name)


def thousands(x, _pos=None):
    return f"{int(x):,}" if x >= 1 else f"{x:g}"


# ------------------------------------------------------------------ activity over time
def fig_activity():
    months = [dt.date.fromisoformat(m + "-01") for m in R["monthly"]["month"]]
    counts = np.array(R["monthly"]["attempts"])
    cap = 180_000
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 2.15), gridspec_kw={"width_ratios": [2.3, 1]})
    clipped = np.minimum(counts, cap)
    colors = [ORANGE if c > cap else BLUE for c in counts]
    a1.bar(months, clipped, width=24, color=colors, linewidth=0)
    for m, c in zip(months, counts):
        if c > cap:
            a1.annotate(f"{c / 1000:.0f}k in February 2021\n(bar cut)", xy=(m, cap),
                        xytext=(m + dt.timedelta(days=150), cap * 0.86), fontsize=7, color=INK2,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
            a1.plot([m - dt.timedelta(days=12), m + dt.timedelta(days=12)], [cap * 0.97, cap * 0.99],
                    color="white", lw=2)
    a1.set_ylim(0, cap * 1.02)
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, p: f"{int(x / 1000)}k"))
    a1.set_ylabel("Attempts per month")
    a1.grid(axis="x", visible=False)
    panel(a1, "a", "Attempts per month")
    base = np.array(R["month_of_year_share"]["baseline"]) * 100
    ay = np.array(R["month_of_year_share"]["ay2526"]) * 100
    xs = np.arange(12)
    a2.bar(xs - 0.2, base, color=BLUE, width=0.4, linewidth=0, label="2021/22–2024/25")
    a2.bar(xs + 0.2, ay, color=ORANGE, width=0.4, linewidth=0, label="2025/26 (bonus)")
    a2.set_xticks(xs, list("JFMAMJJASOND"))
    a2.set_ylabel("Share of the year's attempts (%)")
    a2.grid(axis="x", visible=False)
    a2.legend(loc="upper center", bbox_to_anchor=(0.47, 1.0), handlelength=1, borderaxespad=0.1, fontsize=6.8)
    panel(a2, "b", "Month of year")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_activity")


def fig_heatmap():
    maps = [np.array(R["hour_weekday"], dtype=float), np.array(R["hour_weekday_2526"], dtype=float)]
    maps = [m / m.sum() * 100 for m in maps]
    vmax = max(m.max() for m in maps)
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 1.8), sharey=True)
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fd"] + SEQ)
    for ax, m, letter, title in zip(axes, maps, "ab", ("Baseline, Sep 2021 – Aug 2025", "2025/26 (bonus scheme)")):
        im = ax.imshow(m, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=vmax)
        ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        ax.set_xticks(range(0, 24, 3), [f"{h:02d}" for h in range(0, 24, 3)])
        ax.set_xlabel("Hour of the day")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        panel(ax, letter, title)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015)
    cb.set_label("% of attempts", fontsize=7.5)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7)
    save(fig, "fig_heatmap")


def fig_engagement():
    counts = np.array(R["attempts_per_key"])
    days = np.array(R["active_days_per_key"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 2.0))
    xs = np.sort(counts)
    ccdf = 1 - np.arange(len(xs)) / len(xs)
    a1.loglog(xs, ccdf, color=BLUE, lw=2)
    a1.set_xlabel("Attempts per browser key")
    a1.set_ylabel("Keys with at least\nthis many attempts")
    a1.set_yticks([1, 0.1, 0.01, 0.001, 0.0001], ["100 %", "10 %", "1 %", "0.1 %", "0.01 %"])
    a1.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(thousands))
    a1.minorticks_off()
    notes = {50: ("half of the keys:\n{} or more", 0.0045), 90: ("one key in ten:\n{} or more", 0.0006),
             99: ("one in a hundred:\n{} or more", 0.45)}
    for q in (50, 90, 99):
        v = np.percentile(counts, q)
        a1.plot([v, v], [1e-4, 1 - q / 100], color=MUTED, lw=0.6, ls=(0, (3, 3)))
        a1.plot([v], [1 - q / 100], color=ORANGE, marker="o", ms=4, mec="white", mew=0.8)
        text, y = notes[q]
        a1.text(v * (1.12 if q == 99 else 0.9), y, text.format(f"{v:,.0f}"), fontsize=6.6, color=INK2,
                ha="left" if q == 99 else "right", va="center", linespacing=1.15)
    a1.set_ylim(6e-5, 1.6)
    panel(a1, "a", "Attempts per key")
    bins = np.minimum(days, 15)
    hist = np.bincount(bins)[1:]
    xs2 = np.arange(1, 16)
    a2.bar(xs2, hist / hist.sum() * 100, color=BLUE, width=0.72, linewidth=0)
    a2.set_xticks([1, 2, 3, 5, 10, 15], ["1", "2", "3", "5", "10", "$\\geq$15"])
    a2.set_xlabel("Days with practice per key")
    a2.set_ylabel("Share of keys (%)")
    a2.grid(axis="x", visible=False)
    panel(a2, "b", "Days with practice")
    fig.tight_layout(w_pad=2)
    save(fig, "fig_engagement")


def strip_box(ax, groups, labels, colors, ylabel, show_median=True):
    rng = np.random.default_rng(3)
    for i, (g, c) in enumerate(zip(groups, colors)):
        g = np.asarray(g) * 100
        x = i + rng.uniform(-0.18, 0.18, len(g))
        ax.scatter(x, g, s=5, color=c, alpha=0.45, linewidths=0)
        q1, med, q3 = np.percentile(g, [25, 50, 75])
        ax.add_patch(plt.Rectangle((i - 0.3, q1), 0.6, q3 - q1, fill=False, ec=INK, lw=0.8))
        ax.plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=1.6)
        if show_median:
            ax.text(i + 0.33, med, f"{med:.0f}", va="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(groups)), labels)
    ax.set_ylim(-3, 103)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


def fig_items():
    items = [i for i in R["items"] if i["type"] in TYPE_COLOR]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(FULL_W, 2.3), gridspec_kw={"width_ratios": [1.15, 1, 1.25]})
    types = ["Multiple choice", "Symbolic (keyboard)", "Clickable image"]
    strip_box(a1, [[i["p_first"] for i in items if i["type"] == t] for t in types],
              ["Multiple\nchoice", "Keyboard", "Clickable\nimage"], [TYPE_COLOR[t] for t in types], "First-attempt success rate (%)")
    panel(a1, "a", "By question type")
    lv = ["Easy", "Medium", "Hard"]
    strip_box(a2, [[i["p_first"] for i in items if i["level"] == l] for l in lv], lv, [SEQ[2], SEQ[4], SEQ[6]], "")
    panel(a2, "b", "By difficulty label")
    for t in types:
        pts = [(i["median_time"], i["p_first"]) for i in items if i["type"] == t and i["median_time"] == i["median_time"]]
        if pts:
            x, y = zip(*pts)
            a3.scatter(x, np.array(y) * 100, s=7, color=TYPE_COLOR[t], alpha=0.55, linewidths=0,
                       label={"Multiple choice": "Multiple choice", "Symbolic (keyboard)": "Keyboard", "Clickable image": "Clickable image"}[t])
    a3.set_xscale("log")
    a3.set_xlabel("Median time on first attempt (s)")
    a3.set_ylabel("First-attempt success rate (%)")
    a3.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(thousands))
    a3.grid(axis='both', visible=True)
    panel(a3, "c", "Time and success rate (per question)")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_items")


def fig_persistence():
    ps = R["persistence"]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(FULL_W, 2.3), gridspec_kw={"width_ratios": [1.3, 1.05, 0.8]})
    ks = ps["k"][:5]
    aw = np.array(ps["after_wrong"][:5]) * 100
    ar = np.array(ps["after_right"][:5]) * 100
    a1.plot([1], [ps["first"] * 100], color=INK, marker="s", ms=4.5, mec="white", mew=1, lw=0, label="first attempt")
    a1.text(1, ps["first"] * 100 + 2.5, f"{ps['first'] * 100:.0f}", ha="center", fontsize=6.8, color=INK)
    a1.plot(ks, ar, color=BLUE, lw=2, marker="o", ms=4.5, mec="white", mew=1, label="after a correct answer")
    a1.plot(ks, aw, color=ORANGE, lw=2, marker="o", ms=4.5, mec="white", mew=1, label="after a wrong answer")
    for kk, v1, v2 in zip(ks, ar, aw):
        a1.text(kk, v1 + 2.5, f"{v1:.0f}", ha="center", fontsize=6.8, color=INK)
        a1.text(kk, v2 - 6.5, f"{v2:.0f}", ha="center", fontsize=6.8, color=INK)
    a1.set_xticks([1, *ks], ["1st", *[str(k) for k in ks]])
    a1.set_ylim(20, 100)
    a1.set_xlabel("Attempt number on the same question")
    a1.set_ylabel("Correct (%)")
    a1.legend(loc="lower right", handlelength=1.2, borderaxespad=0.1, fontsize=6.6)
    panel(a1, "a", "Success by the result before")
    ats = np.array(R["attempts_to_success"][1:], dtype=float)
    ats = ats / ats.sum() * 100
    xs = np.arange(1, len(ats) + 1)
    a2.bar(xs, ats, color=BLUE, width=0.72, linewidth=0)
    a2.set_xticks(xs, [str(x) if x < len(ats) else f"{x}+" for x in xs])
    a2.set_xlabel("Attempts until first success")
    a2.set_ylabel("Solved questions (%)")
    a2.grid(axis="x", visible=False)
    panel(a2, "b", "Attempts to success")
    pr = R["pdf_retry"]
    vals = [pr["without"] * 100, pr["with"] * 100]
    a3.bar([0, 1], vals, color=[BLUE, ORANGE], width=0.6, linewidth=0)
    for i, v in enumerate(vals):
        a3.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=7)
    a3.set_xticks([0, 1], ["solution\nnot opened", "solution\nopened"])
    a3.set_ylim(0, 100)
    a3.set_ylabel("Next attempt correct (%)")
    a3.grid(axis="x", visible=False)
    panel(a3, "c", "After a wrong answer")
    fig.tight_layout(w_pad=1.3)
    save(fig, "fig_persistence")


KB_LABEL = {   # patterns of the answer relative to the accepted solution (not inferred reasoning)
    "Equivalent to an accepted answer": "Equivalent to an accepted answer",
    "Missing term(s)": "Term or factor missing", "Extra term(s)": "Extra term", "Sign error": "Sign differs",
    "View factor error": "View factor dropped or added", "Black-body assumption (emissivity omitted)": "Emissivities set to one",
    "Reflectance and transmittance confused": "$\\rho$ and $\\tau$ swapped",
    "Complement error (1 - F)": "Complement $1-x$ of the value",
    "Decimal approximation": "Rounded decimal", "Simple-fraction guess": "Simple fraction (0, 1, 1/2, 1/3, ...)",
    "Other numeric value": "Other number", "Index (subscript) confusion": "Subscript differs",
    "Exponent or power": "Exponent differs", "One quantity substituted": "One symbol substituted",
    "Other": "No pattern", "Outside parser grammar": "No pattern: answer not readable",
}


def fig_kb():
    tax = R["kb_taxonomy"]
    by_year = {int(y): v for y, v in R["kb_taxonomy_by_year"].items()}
    n_year = {int(y): n for y, n in R["kb_substantive_by_year"].items()}
    years = sorted(by_year)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 2.75), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]})
    cats = sorted((k for k, v in tax.items() if v > 0.0005), key=lambda k: tax[k])
    labels = [KB_LABEL.get(k, k) for k in cats]
    vals = [tax[k] * 100 for k in cats]
    ys = np.arange(len(vals))
    uncaptured = [l.startswith("No pattern") for l in labels]
    a1.barh(ys, vals, color=[MUTED if u else BLUE for u in uncaptured], height=0.68, linewidth=0)
    for y, v in zip(ys, vals):
        a1.text(v + 0.6, y, f"{v:.1f}", va="center", fontsize=7)
    a1.set_yticks(ys, labels)
    a1.set_xlabel("Share of the full wrong answers (%)")
    a1.grid(axis="y", visible=False)
    a1.set_xlim(0, max(vals) * 1.15)
    a1.set_ylim(-0.6, len(vals) - 0.4)
    panel(a1, "a", "All years")
    # (b) the same rows per calendar year; square-root shading so that the small groups stay distinguishable,
    # grey for the answers that no rule captured as in (a)
    norm = matplotlib.colors.PowerNorm(0.5, vmin=0, vmax=max(vals) * 1.1)
    blues = LinearSegmentedColormap.from_list("seq", ["#f4f8fd"] + SEQ)
    greys = LinearSegmentedColormap.from_list("grey", ["#f7f7f5", "#e4e3df", "#c9c8c3", "#a9a8a3", MUTED, "#6c6b67",
                                                       INK2, "#3a3937"])
    for i, (k, u) in enumerate(zip(cats, uncaptured)):
        for j, yr in enumerate(years):
            v = by_year[yr].get(k, 0) * 100
            rgb = (greys if u else blues)(norm(v))[:3]
            a2.add_patch(matplotlib.patches.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=rgb, edgecolor="white",
                                                      linewidth=1.2))
            dark = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 0.45
            a2.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.3, color="white" if dark else INK)
    a2.set_xlim(-0.5, len(years) - 0.5)
    a2.set_xticks(range(len(years)), [f"{yr}\n{n_year[yr]:,}" for yr in years])
    a2.tick_params(axis="both", length=0)
    a2.set_xlabel("Year and number of answers")
    a2.grid(False)
    for s in a2.spines.values():
        s.set_visible(False)
    panel(a2, "b", "By year (%)")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_kb")


def fig_calibration():
    cal = R["calibration"]
    s = np.array(cal["self"])
    y = np.array(cal["score"]) * 100
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 2.3))
    rng = np.random.default_rng(5)
    a1.scatter(s + rng.uniform(-2.5, 2.5, len(s)), y + rng.uniform(-1.5, 1.5, len(y)), s=7, color=BLUE,
               alpha=0.35, linewidths=0)
    bins = [(10, 30), (40, 50), (60, 70), (80, 100)]
    mx, my, lo, hi = [], [], [], []
    for b0, b1 in bins:
        m = (s >= b0) & (s <= b1)
        if m.sum() >= 5:
            v = y[m]
            se = v.std(ddof=1) / math.sqrt(len(v))
            mx.append(s[m].mean())
            my.append(v.mean())
            lo.append(1.96 * se)
    a1.errorbar(mx, my, yerr=lo, color=ORANGE, lw=2, marker="o", ms=5, mec="white", mew=1, capsize=2)
    a1.plot([0, 100], [0, 100], color=MUTED, lw=0.8, ls=(0, (3, 3)))
    a1.text(31, 22, "equal values", rotation=38, ha="center", va="center", fontsize=6.8, color=INK2,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
    a1.set_xlim(0, 105)
    a1.set_ylim(-5, 105)
    a1.set_xlabel("Self-estimated learning of the chapter (%)")
    a1.set_ylabel("Score in the series just played (%)")
    panel(a1, "a", "Self-estimate and series score")
    conf = np.array(R["confidence_28"])
    groups = [(1, 3), (4, 5), (6, 7), (8, 10)]
    data = [conf[(conf[:, 0] >= g0) & (conf[:, 0] <= g1), 1] * 100 for g0, g1 in groups]
    labels = [f"{g0}–{g1}\n(n={len(d)})" for (g0, g1), d in zip(groups, data)]
    strip_box(a2, [d / 100 for d in data], labels, [SEQ[2], SEQ[3], SEQ[5], SEQ[6]], "Earlier success rate (%)")
    a2.set_xlabel("Confidence before the T-tasks (1–10)")
    panel(a2, "b", "Confidence and earlier results")
    fig.tight_layout(w_pad=2)
    save(fig, "fig_calibration")


# ------------------------------------------------------------------ screenshots
def load(name, crop=None):
    img = plt.imread(os.path.join(SCREENS, name + ".png"))
    if crop:
        x0, y0, x1, y1 = crop
        img = img[y0:y1, x0:x1]
    return img


def gallery(name, panels, ncols, width, height, hspace=0.12, wspace=0.04):
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height))
    axes = np.atleast_1d(axes).ravel()
    for ax, (letter, title, img) in zip(axes, panels):
        ax.imshow(img, interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s_ in ax.spines.values():
            s_.set_visible(True)
            s_.set_color(GRID)
        ax.set_title(f"({letter}) {title}", loc="left", fontsize=8.5)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.subplots_adjust(hspace=hspace, wspace=wspace, left=0.005, right=0.995, top=0.96, bottom=0.01)
    fig.savefig(os.path.join(FIG, name + ".pdf"), dpi=220)
    plt.close(fig)
    print("wrote", name)


def gallery_rows(name, rows, width, gap=0.07, title_h=0.2):
    """Screenshot gallery with two columns; every row is as tall as its tallest crop (no letterboxing gaps)."""
    col_w = (width - gap) / 2
    heights = [max(col_w * img.shape[0] / img.shape[1] for _, _, img in row) for row in rows]
    total = sum(heights) + title_h * len(rows) + gap * (len(rows) - 1)
    fig = plt.figure(figsize=(width, total))
    y = total
    for row, h in zip(rows, heights):
        y -= title_h
        for j, (letter, title, img) in enumerate(row):
            hi = col_w * img.shape[0] / img.shape[1]
            x0 = j * (col_w + gap)
            ax = fig.add_axes([x0 / width, (y - hi) / total, col_w / width, hi / total])
            ax.imshow(img, interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_visible(True)
                s_.set_color(GRID)
            fig.text(x0 / width, (y + 0.04) / total, f"({letter}) {title}", fontsize=8.5, ha="left", va="bottom")
        y -= h + gap
    fig.savefig(os.path.join(FIG, name + ".pdf"), dpi=230, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=110, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def fig_ui():
    kb = (294, 518, 2010, 1485)          # crops in screenshot pixels (2560 x 1800): question card without margins
    gallery_rows("fig_ui_players", [
        [("a", "Keyboard answer in another form: accepted", load("kb-equivalent", kb)),
         ("b", "Keyboard answer with the fluid conductivity: rejected", load("kb-wrong", kb))],
        [("c", "Multiple choice with red-pen marking", load("mc-feedback", (294, 205, 2330, 1560))),
         ("d", "Clickable image: choose the curve shape for each box", load("bs-profile-21", (294, 400, 2330, 1357)))],
        [("e", "Energy balance on a control volume", load("eb-test", (294, 538, 2330, 1472))),
         ("f", "A series presented as an exam booklet", load("series-page", (109, 192, 2445, 1254)))],
    ], FULL_W)
    gallery("fig_ui_paths", [
        ("a", "RWTH map: convection", load("learning-path-convection", (60, 200, 2500, 1800))),
        ("b", "Practice map: radiation view factors", load("learning-path-viewfactors", (60, 200, 2500, 1800))),
    ], 2, FULL_W, 2.45)
    gallery("fig_ui_academy", [
        ("a", "Heat Academy: textbook section", load("academy-section", (0, 0, 2560, 1500))),
        ("b", "Presentation mode of the same section", load("academy-present", (0, 0, 2560, 1500))),
    ], 2, FULL_W, 2.2)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def fig_bonus_terms(G):
    t = G["terms"]
    weeks = np.arange(22)
    fig, ax = plt.subplots(figsize=(FULL_W, 2.1))
    ax.plot(weeks, np.array(t["WS24"]["weekly"]) / 1000, color=MUTED, lw=2, marker="o", ms=3.5, mec="white", mew=0.8,
            label="2024/25 (no bonus)")
    ax.plot(weeks, np.array(t["WS25"]["weekly"]) / 1000, color=BLUE, lw=2, marker="o", ms=3.5, mec="white", mew=0.8,
            label="2025/26 (bonus scheme)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.50, 0.66), frameon=True, framealpha=0.95, edgecolor="none")
    start = dt.date(2025, 10, 1)
    labels = {"cond": "conduction", "conv": "convection", "rad": "radiation", "mass": "mass transfer"}
    top = max(t["WS25"]["weekly"]) / 1000
    for ch, d in G["deadlines"].items():
        w = (dt.date.fromisoformat(d) - start).days / 7
        ax.axvline(w, color=ORANGE, lw=0.8, ls=(0, (3, 2)))
        ax.text(w + 0.15, top * 0.97, labels[ch], rotation=90, va="top", fontsize=6.8, color=INK2)
    w = t["WS25"]["exam_week"]
    ax.axvline(w, color=INK, lw=0.8)
    ax.text(w + 0.15, top * 0.97, "exam 2026", rotation=90, va="top", fontsize=6.8, color=INK)
    w = t["WS24"]["exam_week"]
    ax.axvline(w, color=MUTED, lw=0.8)
    ax.text(w - 0.15, top * 0.6, "exam 2025", rotation=90, va="top", ha="right", fontsize=6.8, color=INK2)
    ax.set_xticks(range(0, 22, 2), [(start + dt.timedelta(days=7 * k)).strftime("%d %b") for k in range(0, 22, 2)])
    ax.set_ylabel("Attempts per week (thousands)")
    ax.set_xlabel("Week of the winter term (dates of 2025/26; 2024/25 aligned by week)")
    ax.set_xlim(-0.5, 21.5)
    save(fig, "fig_bonus_terms")


def fig_exam(G):
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 4.5))
    (a1, a2), (a3, a4) = axes
    by = G["by_bonus"]
    strip_box(a1, [np.array(b["values"]) / 60 for b in by], [f"{b['k']}\n(n={len(b['values'])})" for b in by],
              [SEQ[2], SEQ[3], SEQ[4], SEQ[5], SEQ[6]][:len(by)], "Exam points without bonus",
              show_median=False)
    a1.set_yticks([0, 25, 50, 75, 100], ["0", "15", "30", "45", "60"])
    a1.axhline(50, color=ORANGE, lw=0.8, ls=(0, (3, 2)))
    
    a1.set_xlabel("Bonus points earned")
    panel(a1, "a", "Exam points")
    ks = [b["k"] for b in by]
    pr = [100 * b["pass"] for b in by]
    lo = [100 * (b["pass"] - b["lo"]) for b in by]
    hi = [100 * (b["hi"] - b["pass"]) for b in by]
    a2.errorbar(ks, pr, yerr=[lo, hi], color=BLUE, lw=0, elinewidth=1.5, marker="o", ms=5.5, mec="white", mew=1,
                capsize=2.5)
    for k, v in zip(ks, pr):
        a2.text(k + 0.13, v, f"{v:.0f}", fontsize=7, va="center", color=INK)
    a2.set_ylim(50, 100)
    a2.set_xlim(-0.4, 4.5)
    a2.set_xticks(ks)
    a2.set_xlabel("Bonus points earned")
    a2.set_ylabel("Students who passed (%)")
    a2.grid(axis="x", visible=False)
    panel(a2, "b", "Pass rate")
    tz = G["task_z_by_bonus"]
    chs = [("cond", "Conduction\n(Task 2)"), ("conv", "Convection\n(Task 3)"), ("rad", "Radiation\n(Task 4)")]
    for i, (c, lab) in enumerate(chs):
        for off, key, col in ((-0.12, "without", MUTED), (0.12, "with", BLUE)):
            m, se, n = tz[c][key]
            a3.errorbar(i + off, m, yerr=1.96 * se, color=col, marker="o", ms=5.5, mec="white", mew=1, capsize=2.5,
                        lw=1.5, label={"with": "with the bonus point of the chapter",
                                       "without": "without it"}[key] if i == 0 else None)
    a3.set_xticks(range(3), [l for _, l in chs])
    a3.axhline(0, color=MUTED, lw=0.6)
    a3.set_ylabel("Score in the task\n(standard deviations from the mean)")
    a3.set_ylim(-0.5, 0.62)
    a3.set_xlim(-0.5, 2.5)
    a3.grid(axis="x", visible=False)
    a3.legend(loc="upper left", fontsize=6.8, handletextpad=0.3, borderaxespad=0.2, ncol=2, columnspacing=1.0)
    panel(a3, "c", "Exam task of each chapter")
    fr = np.array(G["facility_vs_raw"])
    a4.scatter(fr[:, 0] * 100, fr[:, 1], s=8, color=BLUE, alpha=0.4, linewidths=0, label="one student")
    qs = G["facility_quartiles"]
    edges = np.percentile(fr[:, 0] * 100, [0, 25, 50, 75, 100])
    mids = (edges[:-1] + edges[1:]) / 2
    a4.plot(mids, [q["raw"] for q in qs], color=ORANGE, lw=2, marker="o", ms=5, mec="white", mew=1,
            label="mean of each quarter")
    a4.axhline(30, color=ORANGE, lw=0.8, ls=(0, (3, 2)))
    a4.set_xlabel("First-attempt success rate on the platform (%)")
    a4.set_ylabel("Exam points without bonus")
    a4.set_ylim(0, 62)
    a4.legend(loc="lower right", fontsize=6.8, handletextpad=0.3, borderaxespad=0.2, frameon=True, framealpha=0.9,
              edgecolor="none")
    panel(a4, "d", "Accuracy of practice and exam points")
    fig.tight_layout(w_pad=1.6, h_pad=1.2)
    save(fig, "fig_exam")


if __name__ == "__main__":
    fig_activity()
    fig_heatmap()
    fig_engagement()
    fig_items()
    fig_persistence()
    fig_kb()
    fig_calibration()
    if os.path.isdir(os.path.join(PAPER, "figures", "screens")):      # interface figures need the screenshots
        fig_ui()
    gpath = os.path.join(PAPER, "generated", "grades.json")
    if os.path.exists(gpath):
        G = json.load(open(gpath, encoding="utf-8"))
        fig_bonus_terms(G)
        # per-student values for the exam figure live outside the paper folder (argument 2: data dir)
        ppath = os.path.join(sys.argv[2], "grades_private.json") if len(sys.argv) > 2 else ""
        if os.path.exists(ppath):
            P = json.load(open(ppath, encoding="utf-8"))
            for b in G["by_bonus"]:
                b["values"] = P["by_bonus_values"][str(b["k"])]
            G["facility_vs_raw"] = P["facility_vs_raw"]
            fig_exam(G)
