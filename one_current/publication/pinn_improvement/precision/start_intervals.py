"""Paired resampling and figures for the one-current hybrid start experiment."""

from base64 import b64encode
import csv
from io import BytesIO

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPLICATES = 5000
SEED = 236
# CSV key, output units, multiplier from stored scores
METRICS = [
    ("initial_D_rel_L2_pct", "%", 1),
    ("initial_t_RMSE", "unitless", 1),
    ("D_rel_L2_pct", "%", 1),
    ("t_RMSE", "unitless", 1),
    ("t_rel_L2_pct", "%", 1),
    ("c_rmse_clean_mM", "mM", 1),
    ("c_rmse_wall_clean_mM", "mM", 1),
    ("iterations", "steps", 1),
    ("fit_s", "ms", 1000),
]
PANELS = [
    ("D_rel_L2_pct", "Diffusivity  ·  relative L₂ error (%)", .8, 4, 1),
    ("t_RMSE", "Transference number  ·  RMSE", .008, 6, 3),
    ("c_rmse_clean_mM", "Concentration  ·  clean-field RMSE (mM)", .16, 5, 2),
    ("fit_s", "Hybrid fit time (ms)", 120, 2, 0),
]


def intervals(n, get):
    """Resample whole material pairs. Estimate median differences within pairs."""
    idx = np.random.default_rng(SEED).integers(0, n, (REPLICATES, n))
    stats = {}
    for key, unit, scale in METRICS:
        x = get(key)*scale
        assert x.shape == (n, 2) and np.isfinite(x).all()
        for start, v in (("center", x[:, 0]), ("fno", x[:, 1]),
                         ("center_minus_fno", x[:, 0]-x[:, 1])):
            p10, med, p90 = np.percentile(v, [10, 50, 90])
            low, high = np.percentile(np.median(v[idx], axis=1), [2.5, 97.5])
            units = "percentage points" if unit=="%" and start=="center_minus_fno" else unit
            stats[key, start] = dict(n=n, metric="fit_ms" if key=="fit_s" else key,
                unit=units, start=start, median=med, ci95_low=low, ci95_high=high,
                p10=p10, p90=p90, resamples=REPLICATES, seed=SEED)
    return stats


def save_intervals(out, rows):
    with (out/"intervals.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure(out, n, stats):
    """Save the same PNG shown in the self-contained comparison report."""
    ink, gray = "#152e41", "#52697c"
    colors = {"center": "#345b9b", "fno": "#087467"}
    fig = plt.figure(figsize=(9, 6.85), dpi=210, facecolor="white")
    fig.text(.038, .945, "Hybrid inversion by starting point", weight="bold",
             color=ink, fontsize=16)
    fig.text(.96, .947, f"{n} test materials", ha="right", fontsize=11, color=gray)
    fig.text(.038, .900, "One current per material   /   Corrected Gaussian noise   /   290 × 151   /   Zero penalty",
             color=gray, fontsize=10)
    legend = fig.add_axes([0, .824, 1, .054], xlim=(0, 1), ylim=(0, 1))
    legend.axis("off")
    legend.plot(.05, .5, "o", ms=6.8, color=ink)
    legend.text(.07, .5, "Median", color=ink, fontsize=10, va="center")
    legend.plot([.21, .255], [.5, .5], lw=5, solid_capstyle="butt", color=ink)
    legend.text(.27, .5, "95% confidence interval", color=ink, fontsize=10, va="center")
    legend.plot([.58, .65], [.5, .5], lw=1.2, marker="|", ms=9, color=gray)
    legend.text(.666, .5, "10th–90th percentiles", color=ink, fontsize=10, va="center")
    for i, (key, label, xmax, precision, decimals) in enumerate(PANELS):
        if key == "fit_s":
            p90_max = max(stats[key, s]["p90"] for s in colors)
            xmax = max(xmax, 40*np.ceil(p90_max/40))
        bottom = .675-.193*i
        ax = fig.add_axes([.135, bottom, .47, .096])
        ax.set(xlim=(0, xmax), ylim=(-.55, 1.55))
        ticks = np.linspace(0, xmax, 5)
        ax.set_xticks(ticks, ["0" if v==0 else f"{v:.{decimals}f}" for v in ticks])
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=8.6, colors=gray, length=0, pad=3)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#d9e4ea", lw=.75)
        ax.set_axisbelow(True)
        fig.text(.038, bottom+.106, label, fontsize=10.6, color=ink, weight="bold")
        for x, title in ((.726,"Median"), (.866,"95% interval")):
            fig.text(x, bottom+.106, title, fontsize=9, color=gray,
                     ha="right" if x==.726 else "center")
        for y, start in ((1, "center"), (0, "fno")):
            r = stats[key, start]
            med, lo, hi, p10, p90 = (r[k] for k in ("median","ci95_low","ci95_high","p10","p90"))
            assert 0 <= p10 <= lo <= med <= hi <= p90 <= xmax
            color = colors[start]
            ax.plot([p10,p90], [y,y], lw=1.2, color=color, marker="|", ms=9, mew=1.3)
            ax.plot([lo,hi], [y,y], lw=5, color=color, solid_capstyle="butt")
            ax.scatter([med],[y],s=55,facecolor=color,edgecolor="white",lw=1.1,zorder=5)
            yf = bottom + .096*(y+.55)/2.10
            fig.text(.038,yf,"Center" if y else "FNO",va="center",
                     fontsize=10, color=color, weight="bold")
            fig.text(.726,yf,f"{med:.{precision}f}",va="center",ha="right",color=ink,fontsize=10)
            fig.text(.866,yf,f"{lo:.{precision}f} – {hi:.{precision}f}",
                     va="center",ha="center",color=gray,fontsize=9.6)
    fig.text(.038, .025, "95% intervals use 5,000 paired material resamples. Fit time excludes FNO inference.",
             fontsize=9.4, color=gray)
    buf = BytesIO()
    fig.savefig(buf,format="png")
    plt.close(fig)
    png = buf.getvalue()
    (out / f"error_bars_{n}.png").write_bytes(png)
    return b64encode(png).decode("ascii")
