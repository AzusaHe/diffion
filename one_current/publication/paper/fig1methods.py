"""Figure 1. Reproduce from the saved one-trajectory estimates, without fitting."""
from pathlib import Path
import csv
import os
import tempfile

out = Path(__file__).resolve().parent
analysis = out.parent / "analysis"
cache = tempfile.TemporaryDirectory(prefix="fig1_", dir=out)
os.environ["MPLCONFIGDIR"] = cache.name
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

ink, blue, rust, teal, slate = "#122638", "#305AA4", "#A44A1E", "#086A5C", "#476076"
grid = "#D7E1E8"
methods = [
    ("fno",      "FNO",                    slate, "o"),
    ("baseline", "Standard PINN (FNO)",    blue,  "o"),
    ("bo",       "BO",                     rust,  "^"),
    ("cmaes",    "CMA-ES",                 rust,  "^"),
    ("nm",       "NM",                     rust,  "^"),
    ("jax",      "L-BFGS-B",               rust,  "^"),
    ("no_prior", "Hybrid method", teal,  "s"),
]
D, T, F = "D_rel_L2_pct", "t_RMSE", "fit_s"
titles = {D: r"$\mathcal{D}$ error (%)", T: r"$t_+^0$ RMSE", F: "Fit time (s)"}

def load(name):
    with (analysis / name).open(encoding="utf-8-sig") as file:
        return [r for r in csv.DictReader(file) if r["currents"] == "1"]

summary = {r["method"]: r for r in load("matched_summary.csv")}
materials = load("matched_materials.csv")

def value(m, field, percentile=50):
    return float(summary[m][f"{field}_p{percentile}"])

ids = {r["material_id"] for r in materials if r["method"] == "fno"}
assert len(ids) == 300
for m, *_ in methods:
    subset = [r for r in materials if r["method"] == m]
    assert {r["material_id"] for r in subset} == ids
    assert int(summary[m]["n"]) == len(subset) == 300
    for q in ((D, T) if m == "fno" else (D, T, F)):
        percentiles = (10, 50, 90)
        np.testing.assert_allclose(
            [value(m,q,p) for p in percentiles],
            np.percentile([float(r[q]) for r in subset], percentiles), rtol=1.e-9,
        )

mpl.rcParams.update({
    "font.family":"DejaVu Sans", "mathtext.fontset":"stix", "font.size":8,
    "text.color":ink, "axes.labelcolor":ink, "axes.titlecolor":ink,
    "xtick.color":ink, "ytick.color":ink, "axes.axisbelow":True,
    **{"axes.spines."+s:False for s in ("left","right","top","bottom")},
})
fig = plt.figure(figsize=(6.4, 5.4), dpi=300)

def style(ax):
    ax.grid(True, which="major", lw=.5, color=grid)
    ax.tick_params(length=0, pad=4, labelsize=7.7)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())

notes = {
    "bo":       ("BO", 7.4, 23, .155, "left"),
    "baseline": ("Standard PINN", 7.4, 5.85, .043, "left"),
    "cmaes":    ("CMA-ES", .50, 21, .132, "center"),
    "nm":       ("NM", .37, 2.93, .018, "center"),
    "jax":      ("L-BFGS-B", 28, .71, .0044, "center"),
    "no_prior": ("Hybrid method", .108, .316, .00198, "left"),
}
for j, q in enumerate((D, T)):
    ax = fig.add_axes([.077 + j*.515, .574, .396, .361])
    ax.set_title(f"({'ab'[j]})  "+titles[q], loc="left", pad=7, weight="bold", fontsize=9.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(.030, 175)
    ax.set_ylim(*[(.155,35), (.001,.23)][j])
    ax.set_xticks([.1,1,10,100], ["0.1","1","10","100"])
    ticks = [[.3,1,3,10,30], [.002,.005,.01,.03,.1,.2]][j]
    ax.set_yticks(ticks, [str(y) for y in ticks])
    ax.set_xlabel("Fit time per material (s)", labelpad=4, fontsize=8.2)
    style(ax)
    ax.axhline(value("fno",q), ls=(0,(4,2.5)), lw=.95, color=slate)
    ax.text(.035, [12.2,.086][j], "FNO", fontsize=7.8, color=slate, va="center")
    for m, name, color, mark in methods[1:]:
        label, x, yd, yt, align = notes[m]
        xy = (value(m,F),value(m,q))
        size = 9.5 if j==1 and m in {"bo","baseline"} else 28 if m=="no_prior" else 21
        ax.scatter(*xy, marker=mark, s=size,
                   facecolor=color, edgecolor="white", linewidth=.43, zorder=5)
        ax.annotate(label, xy, xytext=(x, [yd,yt][j]), color=color,
                    weight="bold" if m=="no_prior" else "normal", fontsize=7.6,
                    ha=align, va="center", bbox=dict(fc="white", ec="none", pad=.4),
                    arrowprops=dict(arrowstyle="-",lw=.68,color=color,shrinkB=2.2,shrinkA=1.2),
                    zorder=3)

table = fig.add_axes([0,0,1,1], frameon=False)
table.set_xlim(0,1)
table.set_ylim(0,1)
table.axis("off")
ys = .367 - np.arange(len(methods)) * .0475
height = .02375
head = .421
table.axhline(.394, lw=.82, color=slate)
for k in [2,6]:
    table.axhline(ys[k]+height,color=grid,lw=.52)
table.axhspan(ys[-1]-height, ys[-1]+height, fc="#E4F3EF", lw=0)
table.text(.003, head, "(c)  Method", weight="bold", fontsize=8.8, va="center")
for i, (m, name, color, mark) in enumerate(methods):
    table.scatter(.011,ys[i],color=color,marker=mark,s=16,linewidths=0)
    table.text(.026,ys[i],name,color=teal if m=="no_prior" else ink,
               fontsize=8,weight="bold" if m=="no_prior" else "normal", va="center")

cols = [
    (D,.275,.407,.486,(.065,55),[.1,1,10]),
    (T,.522,.646,.742,(.00034,.30),[.001,.01,.1]),
    (F,.779,.898,.993,(.009,290),[.1,1,100]),
]
for q, left, right, end, lim, ticks in cols:
    ax = fig.add_axes([left,ys[-1]-height,right-left,ys[0]-ys[-1]+2*height],facecolor="none")
    ax.set_xscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(ys[-1]-height,ys[0]+height)
    ax.set_xticks(ticks,[str(x) for x in ticks])
    ax.set_yticks([])
    style(ax)
    ax.tick_params(labelsize=7.05,pad=3)
    table.text((left+end)*.5,head,titles[q],ha="center",va="center",fontsize=8.7,weight="bold")
    for i,(m,name,color,mark) in enumerate(methods):
        if m=="fno" and q==F:
            table.text(end,ys[i],"Cached",ha="right",va="center",fontsize=7.8,color=slate)
            continue
        low,med,high = [value(m,q,p) for p in (10,50,90)]
        assert lim[0] < low <= med <= high < lim[1]
        ax.plot([low,high],[ys[i],ys[i]],lw=1.58,color=color,alpha=.66,solid_capstyle="round")
        ax.scatter(med,ys[i],s=11 if q==F else 16,marker=mark,color=color,edgecolor="white",linewidth=.33,zorder=4)
        table.text(end,ys[i],format(med,".5f" if q==T else ".3f"),ha="right",va="center",
                   fontsize=8,weight="bold" if m=="no_prior" else "normal",color=teal if m=="no_prior" else ink)
fig.savefig(out/"fig1methods.png",dpi=300,facecolor="white")
plt.close(fig)
