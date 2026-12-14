"""Summarize and plot the continued c-only L-BFGS fits against clean fields."""
import base64
import csv
import html
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


ROOT = Path(__file__).resolve().parent
MATERIALS = (16, 23, 24, 31, 40, 77, 78, 86)
POINTS = tuple(range(0, 501, 25))
WINDOW = 100
THRESHOLD = 2.0
PRIOR = 100
GREEN = "#006d65"
ORANGE = "#b55225"
INK = "#1c333a"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_fits():
    fits = {}
    old = {(int(row["currents"]), int(row["material_id"])): row
           for row in read(ROOT.parent / "lbfgs_measurements.csv")}
    for row in read(ROOT / "measurements.csv"):
        key = int(row["currents"]), int(row["material_id"])
        iteration = int(row["additional_iterations"])
        assert 0 <= iteration <= 500 and int(row["total_iterations"]) == iteration + PRIOR
        fits.setdefault(key, {})[iteration] = row
    assert set(fits) == {(k, mid) for k in (1, 3) for mid in MATERIALS}
    for key, history in fits.items():
        end = max(history)
        assert history[end]["status"] in ("iteration budget", "no parameter change"), f"Unfinished fit {key}"
        assert end == 500 or history[end]["status"] == "no parameter change"
        assert all(i in history for i in POINTS if i <= end), f"Missing checkpoint in {key}"
        for name in ("clean_rmse_mM", "clean_wall_rmse_mM", "clean_interior_rmse_mM"):
            assert np.isclose(float(history[0][name]), float(old[key][name]), rtol=2e-5, atol=1e-4)
        for row in history.values():
            full, wall, interior = (float(row[name]) for name in
                                    ("clean_rmse_mM", "clean_wall_rmse_mM", "clean_interior_rmse_mM"))
            assert full > 0 and np.isclose(full**2, .2 * wall**2 + .8 * interior**2, rtol=1e-6)
            assert np.isclose(float(row["clean_wall_sse_fraction"]), .2 * (wall / full)**2, rtol=1e-6)
    return fits


def stable_endpoint(below):
    # The two qualifying 100-update windows do not overlap. The subsequent
    # checks test every 25 updates for a later departure from the tolerance.
    return next((step for step in POINTS if step >= 2*WINDOW and below[step-WINDOW]
                 and all(below[s] for s in POINTS if s >= step)), None)


def summarize(fits):
    checkpoints, windows = {}, {}
    for k in (1, 3):
        for step in POINTS:
            rows = [fits[k, mid][min(step, max(fits[k,mid]))] for mid in MATERIALS]
            def values(name):
                return np.array([float(row[name]) for row in rows])
            q1, middle, q3 = np.percentile(values("clean_rmse_mM"), [25, 50, 75])
            checkpoints[k,step] = dict(
                currents=k, additional_iterations=step, total_iterations=step+PRIOR, n_materials=len(rows),
                n_carried_forward=sum(step > max(fits[k,mid]) for mid in MATERIALS),
                median_clean_rmse_mM=middle, first_quartile_mM=q1, third_quartile_mM=q3,
                median_wall_clean_rmse_mM=np.median(values("clean_wall_rmse_mM")),
                median_interior_clean_rmse_mM=np.median(values("clean_interior_rmse_mM")),
                median_wall_sse_pct=100*np.median(values("clean_wall_sse_fraction")),
                median_noisy_rmse_mM=np.median(values("noisy_rmse_mM")),
            )
            if step >= WINDOW:
                a = checkpoints[k,step-WINDOW]["median_clean_rmse_mM"]
                change = 100*(a-middle)/a
                windows[k,step] = dict(currents=k, start_additional=step-WINDOW, end_additional=step,
                                       start_total=step-WINDOW+PRIOR, end_total=step+PRIOR,
                                       reduction_mM=a-middle, reduction_pct=change,
                                       below_threshold=bool(abs(change) < THRESHOLD))
    plateau = {}
    for k in (1, 3):
        plateau[k] = stable_endpoint({step: windows[k,step]["below_threshold"]
                                      for step in POINTS if step >= WINDOW})
    return checkpoints, windows, plateau


def individual_plateaus(fits):
    records = []
    for (k, mid), history in sorted(fits.items()):
        end = max(history)
        error = {s: float(history[min(end,s)]["clean_rmse_mM"]) for s in POINTS}
        changes = {s: 100*(error[s-WINDOW]-error[s])/error[s-WINDOW] for s in POINTS if s >= WINDOW}
        stable = stable_endpoint({s: abs(delta)<THRESHOLD for s,delta in changes.items()})
        records.append(dict(currents=k, material_id=mid, accepted_additional_iterations=end,
                            final_clean_rmse_mM=error[500], last_100_reduction_pct=changes[500],
                            final_wall_sse_pct=100*float(history[end]["clean_wall_sse_fraction"]),
                            plateau_additional=stable, plateau_total=stable+PRIOR if stable is not None else None))
    return records


def make_figure(checkpoints, plateau):
    fig, axes = plt.subplots(1, 2, figsize=(10.9, 4.6), sharex=True)
    fig.subplots_adjust(left=.087, right=.972, bottom=.20, top=.72, wspace=.22)
    for k, ax, color in zip((1,3), axes, (GREEN, ORANGE)):
        group = [checkpoints[k,i] for i in POINTS]
        def series(name):
            return [record[name] for record in group]
        middles = series("median_clean_rmse_mM")
        ax.fill_between(POINTS, series("first_quartile_mM"), series("third_quartile_mM"),
                        color=color, alpha=.13, edgecolor="none")
        ax.plot(POINTS, middles, color=color, lw=2.5, marker="o", markersize=3)
        for i, dx, align in ((0, 6, "left"), (-1, -5, "right")):
            ax.annotate(f"{middles[i]:.2f}", xy=(POINTS[i], middles[i]), xytext=(dx,6 if i==0 else -13),
                        textcoords="offset points", fontsize=9, ha=align, color=INK)
        if plateau[k] is not None:
            ax.axvline(plateau[k], color="#637676", lw=1.1, ls="--", zorder=0)
        ax.set_xlim(-4,504)
        ax.set_ylim(0, 1.11*max(series("third_quartile_mM")))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        ax.set_xticks([0,100,200,300,400,500])
        ax.set_xlabel("Additional L-BFGS iterations", fontsize=10)
        ax.text(.97, .90, f"{k} current" + ("s" if k == 3 else ""), transform=ax.transAxes,
                ha="right", va="center", fontsize=13, weight="bold", color=color)
        upper = ax.secondary_xaxis("top", functions=(lambda x:x+PRIOR, lambda x:x-PRIOR))
        upper.set_xticks([100,200,300,400,500,600])
        upper.set_xlabel("Cumulative L-BFGS iterations", fontsize=9, labelpad=5)
        for scale in (ax,upper):
            scale.tick_params(axis="both", length=3.2, labelsize=9, color="#92a3a1")
        upper.spines["top"].set_color("#9baaa8")
        ax.grid(axis="y", color="#e5ebea", lw=.8)
        ax.spines[["top","right"]].set_visible(False)
        for spine in ("bottom","left"):
            ax.spines[spine].set_color("#9baaa8")
    axes[0].set_ylabel("Clean-field RMSE (mM)")
    axes[1].set_ylabel("Clean-field RMSE (mM)")
    fig.text(.035,.947,"Concentration error as L-BFGS continues", fontsize=19,
             fontweight="bold", color=INK)
    fig.text(.035,.888,"Median and middle 50% across eight validation materials. Each panel has its own vertical scale.",
             fontsize=10.2, color="#47626a")
    fig.text(.035,.044,"Training used the corrected-noisy movies. Scores use the matched clean concentrations at the same bins and times.",
             fontsize=9.2, color="#47626a")
    fig.savefig(ROOT/"clean_field_curve.png", dpi=175, facecolor="white")
    plt.close(fig)


def table(headers, rows):
    head = "".join(f'<th scope="col">{html.escape(str(cell))}</th>' for cell in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row)
                   + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def image(path, alt):
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{encoded}">'


def format_plateau(k, plateau):
    point = plateau[k]
    if point is None:
        return "Criterion unmet through +500"
    return f"+{point} ({point+PRIOR} cumulative)"


def write_html(fits, scores, windows, plateau, individuals):
    final = {k:scores[k,500] for k in (1,3)}
    noise = {k: np.median([float(fits[k,mid][0]["noise_rms_mM"]) for mid in MATERIALS]) for k in (1,3)}
    headline = "After 500 additional iterations, median clean-field RMSE was " + " and ".join(
        f"<strong>{final[k]['median_clean_rmse_mM']:.2f} mM</strong> with {text}"
        for k,text in ((1,"one current"),(3,"three currents"))) + "."
    if all(value is None for value in plateau.values()):
        headline += " For each curve, at least one of the final two 100-iteration intervals changed the median error by 2% or more."
    wall_text = (f"At the final checkpoint the outer 20% of the cell accounted for "
                 f"<strong>{final[1]['median_wall_sse_pct']:.1f}%</strong> of squared error with one current "
                 f"and <strong>{final[3]['median_wall_sse_pct']:.1f}%</strong> with three currents.")
    curve = image(ROOT/"clean_field_curve.png","Median and interquartile clean-field errors versus L-BFGS iterations for the two current counts.")
    spatial = image(ROOT/"spatial_error.png","Per-bin clean-field errors before and after continuation; the wall regions are shaded.")
    endpoints = table(["Currents", "Start (mM)", "Final (mM)", "Reduction at +300–400", "Reduction at +400–500", "Plateau checkpoint"],
        [[k, f"{scores[k,0]['median_clean_rmse_mM']:.2f}", f"{final[k]['median_clean_rmse_mM']:.2f}",
          *[f"{windows[k,s]['reduction_mM']:.3f} mM ({windows[k,s]['reduction_pct']:.1f}%)" for s in (400,500)],
          format_plateau(k,plateau)] for k in (1,3)])
    walls = table(["Currents", "Checkpoint", "Full field (mM)", "Walls (mM)", "Interior (mM)", "Squared error at walls"],
        [[k, text, f"{r['median_clean_rmse_mM']:.2f}", f"{r['median_wall_clean_rmse_mM']:.2f}",
          f"{r['median_interior_clean_rmse_mM']:.2f}", f"{r['median_wall_sse_pct']:.1f}%"]
         for k in (1,3) for text,r in (("Start (+0)",scores[k,0]),("Final (+500)",final[k]))])
    details = table(["Additional", "Cumulative", "1 current (mM)", "3 currents (mM)"],
        [[i,i+PRIOR,*[f"{scores[k,i]['median_clean_rmse_mM']:.3f}" for k in (1,3)]] for i in POINTS])
    stable_counts = [sum(r["plateau_additional"] is not None for r in individuals if r["currents"]==k) for k in (1,3)]
    indiv = table(["Currents", "Material", "Final clean RMSE (mM)", "Last 100 reduction", "Squared error at walls",
                   "Additional iterations at plateau"],
                  [[r["currents"], r["material_id"], f"{r['final_clean_rmse_mM']:.3f}", f"{r['last_100_reduction_pct']:.1f}%",
                    f"{r['final_wall_sse_pct']:.1f}%", r["plateau_additional"] if r["plateau_additional"] is not None else "Unmet"]
                   for r in individuals])
    early = [f"{mid} ({k} current{'s' if k==3 else ''}, +{max(hist)})"
             for (k,mid),hist in fits.items() if max(hist)<500]
    stop = ("All 16 fits reached the additional 500-iteration cap." if not early
            else f"Cases that stopped when parameters stopped changing were {', '.join(early)}. At later checkpoints, these fits retain their final values.")
    out = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Continued concentration-only L-BFGS fits</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f9fbfa;color:#233b42;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1100px;margin:auto;padding:42px 32px 55px}}h1,h2{{color:#163238;line-height:1.17}}
h1{{font-size:clamp(31px,4vw,48px);letter-spacing:-.036em;margin:0 0 14px}}h2{{font-size:25px;margin:32px 0 9px}}
p{{margin:9px 0 12px;max-width:91ch}}.lead{{font-size:19px}}.note,figcaption{{font-size:14px;color:#45626b}}
figure{{margin:18px 0}}img{{width:100%;height:auto;display:block;background:white;border:1px solid #d4dfdc}}
figcaption{{margin:6px 0}}details{{margin:16px 0}}summary{{cursor:pointer;font-weight:600}}
.scroll{{overflow-x:auto}}table{{font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse;min-width:570px;font-size:14px}}
th,td{{text-align:right;border-bottom:1px solid #d9e3df;padding:8px;white-space:normal}}th{{background:#e9f1ef}}th:first-child,td:first-child{{text-align:left}}
a{{color:#00685f}}@media(max-width:620px){{main{{padding:22px 14px}}}}
</style></head><body><main><h1>Continuing the concentration-only fits</h1>
<p class="lead">{headline}</p>
<p>The existing 4,546-parameter concentration network was fitted to corrected-noisy 290 × 151 movies for the same eight validation materials. Its clean reference was used only to score reconstructions at the observed positions and times. The raw noisy-to-clean RMS difference was {noise[1]:.2f} mM with one current and {noise[3]:.2f} mM with three. A field fitted to noisy observations can score below this difference against the clean reference.</p>
<h2>Where improvement slows</h2>
<figure>{curve}</figure>{endpoints}
<p class="note">Reductions compare cohort medians over additional iterations 300–400 and 400–500. The plateau checkpoint is the first measured endpoint of two successive nonoverlapping 100-iteration intervals with absolute relative changes below 2% each, provided every later 100-iteration check also stays below 2%. Checks use a 25-iteration spacing. This descriptive threshold is independent of optimizer stopping and does not establish a mathematical error floor.</p>
<details><summary>Clean RMSE at every checkpoint</summary>{details}</details>
<details><summary>Plateau checks for the eight individual materials</summary><p>The same rule applied to individual clean-field errors identified a sustained plateau in {stable_counts[0]}/8 one-current fits and {stable_counts[1]}/8 three-current fits.</p>{indiv}</details>
<h2>How much error remains at the walls?</h2><p>{wall_text}</p>{walls}
<p class="note">Wall and interior RMSE pool all valid times and selected currents within each material. The wall share is the squared error in the outer 29 bins at each end divided by the whole-field sum. Equal error per bin would put 20% at the walls. Each table entry is the median of eight material scores.</p>
<figure>{spatial}<figcaption>Each curve is the median of eight per-material, per-bin RMSE profiles. Times and selected currents are pooled within each material. Shading marks the 10% at each wall.</figcaption></figure>
<h2>Fit conditions</h2>
<p>All 16 fits started at the saved weights after 2,000 Adam updates and 100 L-BFGS iterations. The earlier checkpoint stored the weights only, so L-BFGS rebuilt its curvature history from the first continuation update. Training minimized concentration error against the same native noisy measurements with a strong-Wolfe line search. Iteration counts refer to weight updates. {html.escape(stop)}</p>
<p><a href="measurements.csv">Individual checkpoint scores</a> · <a href="cohort_checkpoints.csv">Cohort medians and quartiles</a> · <a href="plateau_checks.csv">100-iteration changes</a> · <a href="material_plateaus.csv">Individual plateau checks</a> · <a href="spatial_error.csv">Spatial profiles</a> · <a href="clean_field_curve.png">Download the learning curves</a> · <a href="spatial_error.png">Download the wall figure</a> · <a href="../results.html">Previous fit results</a></p>
</main></body></html>"""
    (ROOT/"results.html").write_text(out, encoding="utf-8")


def main():
    fits = load_fits()
    scores, windows, plateau = summarize(fits)
    individuals = individual_plateaus(fits)
    write(ROOT/"cohort_checkpoints.csv", scores.values())
    write(ROOT/"plateau_checks.csv", windows.values())
    write(ROOT/"material_plateaus.csv", individuals)
    make_figure(scores, plateau)
    write_html(fits, scores, windows, plateau, individuals)
    for k in (1,3):
        print(k, "final", scores[k,500], "plateau", plateau[k],
              "last windows", windows[k,400], windows[k,500])


if __name__ == "__main__":
    main()
