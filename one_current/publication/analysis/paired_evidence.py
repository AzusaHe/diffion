"""Rescore existing one- and three-current fits on identical concentration intervals."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PACKET = Path(__file__).resolve().parents[1]
BENCH = PACKET.parent / "clean_gaussian"
sys.path.insert(0, str(BENCH))
from cohort300_metrics import relative_t_error
from report import errors

DOMAINS = {"clean": "Clean", "gaussian_noisy": "Corrected Gaussian"}
METHODS = ("Direct FNO", "Standard PINN from FNO", "JAX from FNO")
METRICS = ("D_relative_pct", "t_RMSE", "t_relative_pct")


def write_csv(name, rows):
    with (PACKET / "tables" / name).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(theta, truth, lower, upper):
    d, t = errors(theta, truth, lower, upper)
    return d, t, relative_t_error(t, truth, lower, upper)


def paired_data():
    folder = BENCH / "jax290_results"
    raw = (folder / "materials.csv").read_bytes()
    manifest = json.loads((folder / "completion_manifest.json").read_text())
    assert manifest["complete"] and hashlib.sha256(raw).hexdigest() == manifest["materials_sha256"]
    fits = list(csv.DictReader(raw.decode().splitlines()))
    with np.load(BENCH / "corrected_noisy_results/material_index.npz") as data:
        test = np.flatnonzero(data["split"] == "test")[:300]
        ids, truth, chosen = (data[key][test] for key in ("ids", "theta", "chosen"))
    summary, materials = [], []
    for domain in DOMAINS:
        bounds, coefficient_sets = {}, {}
        for k in (1, 3):
            group = {int(r["material_id"]): r for r in fits
                     if (r["domain"], r["currents"], r["start"]) == (domain, str(k), "fno")}
            assert set(group) == set(ids) and len(ids) == 300
            ordered = [group[mid] for mid in ids]
            np.testing.assert_array_equal([json.loads(r["current_indices"]) for r in ordered], chosen[:, :k])
            lower, upper = (np.array([float(r[key]) for r in ordered]) for key in ("observed_c_min", "observed_c_max"))
            before, after = (np.array([json.loads(r[key]) for r in ordered]) for key in ("theta0", "theta"))
            for theta, prefix in ((before, "initial_"), (after, "")):
                for values, suffix in zip(errors(theta, truth, lower, upper), ("D_pct", "t_rmse")):
                    np.testing.assert_allclose(values, [float(r[prefix+suffix]) for r in ordered], rtol=1e-8, atol=1e-11)
            with np.load(BENCH / "pinn290_refinement_results" / f"{domain}__{k}__standard__fno__anchor0.npz") as pinn:
                np.testing.assert_array_equal(pinn["ids"], ids)
                np.testing.assert_array_equal(pinn["current_indices"], chosen[:, :k])
                np.testing.assert_allclose(pinn["theta_true"], truth, rtol=1e-6, atol=1e-7)
                np.testing.assert_allclose(pinn["theta0"], before, rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose([pinn["lo"], pinn["hi"]], [lower, upper], rtol=1e-5, atol=1e-6)
                coefficient_sets[k] = dict(zip(METHODS, (before, pinn["theta"].copy(), after)))
            bounds[k] = lower, upper
        low = np.maximum(bounds[1][0], bounds[3][0])
        high = np.minimum(bounds[1][1], bounds[3][1])
        assert np.all(high > low)
        for method in METHODS:
            scored = {k: score(coefficient_sets[k][method], truth, low, high) for k in (1, 3)}
            for i, metric in enumerate(METRICS):
                one, three = scored[1][i], scored[3][i]
                summary.append(dict(domain=domain, method=method, metric=metric, n=len(ids),
                                    one_median=np.median(one), three_median=np.median(three),
                                    median_paired_three_minus_one=np.median(three-one),
                                    improved_three=int(np.sum(three < one))))
            for j, mid in enumerate(ids):
                row = dict(domain=domain, method=method, material_id=int(mid), common_low_M=3*low[j],
                           common_high_M=3*high[j], one_span_M=3*(bounds[1][1][j]-bounds[1][0][j]),
                           three_span_M=3*(bounds[3][1][j]-bounds[3][0][j]))
                for k in (1, 3):
                    row.update({f"{metric}_{k}current": float(v[j]) for metric, v in zip(METRICS, scored[k])})
                materials.append(row)
    write_csv("common_range_summary.csv", summary)
    write_csv("common_range_materials.csv", materials)
    return summary


def figures(summary):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.axisbelow": True})
    colors = ("#237183", "#bf7530")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), sharex=True)
    for col, (domain, label) in enumerate(DOMAINS.items()):
        axes[0, col].set_title(label, loc="left", fontweight="bold")
        for ix, metric in enumerate(METRICS[:2]):
            ax = axes[ix, col]
            for j, method in enumerate(METHODS):
                r = next(r for r in summary if (r["domain"], r["method"], r["metric"]) == (domain, method, metric))
                ax.plot([j-.13, j+.13], [r["one_median"], r["three_median"]], color="#7e8d8d", zorder=1)
                for offset, color, key, marker in zip((-.13, .13), colors, ("one_median","three_median"), ("o", "s")):
                    ax.scatter(j+offset, r[key], color=color, marker=marker, s=55, zorder=3)
            ax.set_yscale("log")
            ax.set_ylim((.002, 50) if ix==0 else (.000018,.28))
            ax.grid(axis="y", color="#dce3e5")
            ax.set_xlim(-.45, 2.45)
            if col==0: ax.set_ylabel("D relative L₂ error (%)" if ix==0 else "t₊ RMSE")
            ax.set_xticks(range(3), ["Direct FNO", "Standard PINN\nfrom FNO", "JAX\nfrom FNO"])
    fig.subplots_adjust(left=.10,right=.97,top=.81,bottom=.16,wspace=.18,hspace=.20)
    fig.suptitle("One versus three currents on the same concentration interval", x=.035,y=.975,ha="left",fontsize=17)
    handles = [plt.Line2D([],[],color=c,marker=m,linestyle="",markersize=7) for c,m in zip(colors,("o","s"))]
    fig.legend(handles, ["One current","Three currents"],loc="upper right",bbox_to_anchor=(.985,.935),ncol=2,frameon=False)
    fig.text(.035,.045,"Median over 300 matched materials. Each pair uses 301 points on the intersection of the two observed ranges. Logarithmic error axes.",fontsize=9)
    fig.savefig(PACKET/"figures/common_range_currents.png",dpi=175)
    plt.close(fig)

    with (BENCH/"ttt_290_results/accuracy_cost.csv").open(encoding="utf-8-sig") as src:
        rows=[r for r in csv.DictReader(src) if r["n_test"]=="300" and r["architecture"]=="fno"]
    fig, axes = plt.subplots(1,2,figsize=(10.1,4.5),sharey=True)
    labels=["Physics residual","D relative L₂","t₊ RMSE"]
    pairs=[("residual_before_median","residual_after_median"),("D_before_median_pct","D_after_median_pct"),
           ("t_before_median_rmse","t_after_median_rmse")]
    for col,(domain,label) in enumerate(DOMAINS.items()):
        ax=axes[col]
        for k,offset,color in zip((1,3),(-.185,.185),colors):
            r=next(r for r in rows if r["domain"]==domain and r["currents"]==str(k))
            ratio=[float(r[b])/float(r[a]) for a,b in pairs]
            ax.bar(np.arange(3)+offset,ratio,width=.35,color=color,label=f"{k} current"+("s" if k==3 else ""))
            for i,v in enumerate(ratio): ax.text(i+offset,v+.09,f"{v:.2f}",ha="center",fontsize=8)
        ax.axhline(1,color="#364c53",linestyle="--",lw=1)
        ax.grid(axis="y",color="#dce3e5")
        ax.set_title(label,loc="left",fontweight="bold")
        ax.set_xticks(range(3),labels)
        ax.set_ylim(0,6.1)
    axes[0].set_ylabel("After TTT / before TTT")
    fig.subplots_adjust(left=.09,right=.975,bottom=.20,top=.76,wspace=.12)
    fig.suptitle("Does reducing the physics residual improve property recovery?",x=.035,y=.98,ha="left",fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.985,.918),ncol=2,frameon=False)
    fig.text(.035,.056,"Ratios of cohort medians for the same 300 materials and FNO checkpoint. Below 1 means the metric fell after 150 adaptation steps.",fontsize=9)
    fig.savefig(PACKET/"figures/ttt_residual_and_recovery.png",dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    figures(paired_data())
