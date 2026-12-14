"""Build the concentration-only pilot report from the per-material measurements."""
import base64
import csv
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator


ROOT = Path(__file__).resolve().parent
METRICS = ("noisy_rmse_mM", "clean_rmse_mM", "clean_wall_rmse_mM",
           "clean_interior_rmse_mM", "noise_rms_mM", "train_seconds")
TEAL = "#076B72"
INDIGO = "#514C91"
OCHRE = "#A64F14"
GREEN = "#367752"
GRAY = "#66747C"
INK = "#24383C"


def load_scores():
    with (ROOT / "measurements.csv").open(newline="", encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in records:
        groups[row["optimizer"], int(row["currents"]), int(row["step"])].append(row)
    ids = {row["material_id"] for row in records}
    assert len(ids) == 8
    summary = {}
    for key, rows in groups.items():
        assert len(rows) == 8 and {r["material_id"] for r in rows} == ids
        summary[key] = {metric: median(float(r[metric]) for r in rows) for metric in METRICS}
    adam_steps = sorted(step for opt, k, step in summary if opt == "Adam" and k == 1)
    assert adam_steps[0] == 0 and adam_steps[-1] == 2000
    assert {step for opt, k, step in summary if opt == "Adam" and k == 3} == set(adam_steps)
    return summary, adam_steps, sorted(map(int, ids))


def load_finish(ids):
    with (ROOT / "lbfgs_measurements.csv").open(newline="", encoding="utf-8-sig") as f:
        runs = list(csv.DictReader(f))
    result = {}
    for k in (1, 3):
        rows = [r for r in runs if int(r["currents"]) == k]
        assert len(rows) == len(ids) and sorted(int(r["material_id"]) for r in rows) == ids
        names = (*METRICS, "total_train_seconds", "adam_seconds", "lbfgs_iterations", "closure_evaluations")
        result[k] = {m: median(float(r[m]) for r in rows) for m in names}
    return result


def make_figure(summary, steps, finish):
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.labelcolor": INK,
                         "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                         "svg.fonttype": "none", "axes.axisbelow": True})
    fig, axs = plt.subplots(2, 2, figsize=(11.6, 9.9), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.105, right=0.975, top=0.858, bottom=0.262, hspace=0.42, wspace=0.18)
    fig.text(0.052, 0.967, "How closely does the existing network fit concentration?",
             va="top", weight="bold", size=20)
    fig.text(0.054, 0.918, "8 validation materials   ·   Corrected-noisy training observations   ·   290 × 151 grid",
             color=GRAY, size=11.5)
    for col, k in enumerate((1, 3)):
        vals = [summary["Adam", k, s] for s in steps]
        def series(key):
            return [v[key] for v in vals]
        upper, lower = axs[:, col]
        upper.set_title(f"{k} current" + ("s" if k == 3 else ""), loc="left", fontsize=15, weight="bold", pad=11)
        upper.plot(steps, series("noisy_rmse_mM"), label="Noisy observations", color=TEAL, linewidth=2.4,
                   marker="o", markersize=5.4)
        upper.plot(steps, series("clean_rmse_mM"), label="Paired clean field", color=INDIGO, linewidth=1.3,
                   linestyle="--", marker="+", markersize=6.3, markeredgewidth=1.2)
        upper.axhline(vals[-1]["noise_rms_mM"], label="Noisy − clean RMS", color=GRAY, linewidth=1.2,
                      linestyle=(0, (2, 2.5)))
        lower.set_title("Error against the paired clean field", loc="left", fontsize=12, weight="bold", pad=9)
        lower.plot(steps, series("clean_wall_rmse_mM"), label="Outer 10% at each wall", color=OCHRE,
                   linewidth=2.2, marker="s", markersize=4.7)
        lower.plot(steps, series("clean_interior_rmse_mM"), label="Interior 80%", color=GREEN,
                   linewidth=2.1, marker="o", markerfacecolor="white", markersize=5)
        lower.set_xlabel("Adam updates to the concentration network", labelpad=9)
        for ax in (upper, lower):
            ax.set_yscale("log")
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines["left"].set_color("#B7C3C3")
            ax.spines["bottom"].set_color("#B7C3C3")
            ax.tick_params(length=3.5, color="#9CA9AD")
            ax.grid(axis="y", which="major", color="#DFE6E6", linewidth=0.8)
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=[1, 2, 5], numticks=11))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
            ax.tick_params(which="minor", axis="y", left=False, labelleft=False)
        upper.set_xlim(-40, 2050)
        lower.set_xticks([0, 500, 1000, 1500, 2000])
    for ax in axs[:, 0]:
        ax.set_ylabel("Median field RMSE (mM)", labelpad=10)
    axs[0, 1].legend(loc="upper right", frameon=True, framealpha=0.93, edgecolor="none", fontsize=9.1)
    axs[1, 1].legend(loc="upper right", frameon=True, framealpha=0.93, edgecolor="none", fontsize=9.1)
    fig.add_artist(plt.Line2D([0.055, 0.968], [0.174, 0.174], transform=fig.transFigure, color="#BAC9C9"))
    fig.text(0.055, 0.144, "Additional L-BFGS fit from the 2,000-update weights", fontsize=12.5, weight="bold")
    for j, k in enumerate((1, 3)):
        start, end = summary["Adam", k, 2000], finish[k]
        x = 0.056 + j * 0.485
        fig.text(x, 0.110, f"{k} current" + ("s" if k == 3 else "") +
                 f"   ·   Noisy RMSE   {start['noisy_rmse_mM']:.2f} → {end['noisy_rmse_mM']:.2f} mM", fontsize=11.2, color=TEAL)
        fig.text(x, 0.083, f"Paired clean RMSE   {start['clean_rmse_mM']:.2f} → {end['clean_rmse_mM']:.2f} mM", fontsize=10.5, color=INDIGO)
    fig.text(0.055, 0.034, "RMSE pools valid bins and frames within each material. Points are medians across materials. Vertical axes are logarithmic.",
             color=GRAY, size=9.6)
    out = ROOT / "concentration_fit.png"
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)
    return out


def result_table(summary, steps):
    headings = ("Currents", "Optimizer", "Update", "Noisy RMSE", "Clean RMSE", "Clean RMSE at walls",
                "Clean RMSE in interior", "Fit time (s)")
    header = "".join(f"<th scope='col'>{escape(h)}</th>" for h in headings)
    body = []
    for opt in sorted({key[0] for key in summary}, key=lambda name: (name != "Adam", name)):
        for k in (1, 3):
            for step in sorted(step for name, count, step in summary if name == opt and count == k):
                if opt == "Adam" and step not in steps:
                    continue
                row = summary[opt, k, step]
                values = [k, opt, step] + [f"{row[metric]:.2f}" for metric in
                         ("noisy_rmse_mM", "clean_rmse_mM", "clean_wall_rmse_mM", "clean_interior_rmse_mM", "train_seconds")]
                body.append("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in values) + "</tr>")
    return f"<div class='scroll'><table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def finish_table(summary, finish):
    headings = ("Currents", "Stage", "Noisy RMSE", "Clean RMSE", "Clean RMSE at walls",
                "Clean RMSE in interior", "Total fit time (s)")
    header = "".join(f"<th scope='col'>{h}</th>" for h in headings)
    body = []
    for k in (1, 3):
        for end, stage in ((False, "2,000 Adam updates"), (True, "After L-BFGS")):
            row = finish[k] if end else summary["Adam", k, 2000]
            keys = ("noisy_rmse_mM", "clean_rmse_mM", "clean_wall_rmse_mM", "clean_interior_rmse_mM",
                    "total_train_seconds" if end else "train_seconds")
            values = [k, stage] + [f"{row[metric]:.2f}" for metric in keys]
            body.append("<tr>" + "".join(f"<td>{v}</td>" for v in values) + "</tr>")
    return f"<div class='scroll'><table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def make_html(summary, steps, ids, image, finish):
    last = {k: summary["Adam", k, 2000] for k in (1, 3)}
    noise1, noise3 = (last[k]["noise_rms_mM"] for k in (1, 3))
    embedded = base64.b64encode(image.read_bytes()).decode("ascii")
    profiles = base64.b64encode((ROOT / "profiles.png").read_bytes()).decode("ascii")
    with (ROOT / "paired_first_current.csv").open(newline="", encoding="utf-8-sig") as f:
        paired = [r for r in csv.DictReader(f) if r["optimizer"] == "Adam+L-BFGS"]
    assert len(paired) == len(ids) and sorted(int(r["material_id"]) for r in paired) == ids
    paired_one, paired_three = [median(float(r[f"noisy_{k}current_fit_rmse_mM"]) for r in paired) for k in (1, 3)]
    all_steps = result_table(summary, steps)
    report = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Concentration-only fit on eight validation materials</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#fafbfa;color:#253b40;font:16px/1.56 system-ui,sans-serif}}
main{{max-width:1090px;margin:auto;padding:44px 32px 54px}}h1,h2{{line-height:1.12;color:#172e32}}
h1{{font-size:clamp(30px,5vw,52px);letter-spacing:-.035em;margin:0 0 13px}}h2{{font-size:24px;margin:38px 0 9px}}
p{{max-width:83ch;margin:7px 0 12px}}.lead{{font-size:19px}}figure{{margin:26px 0 0;padding:0;background:white;border:1px solid #d6e1df}}
img{{width:100%;height:auto;display:block}}.note{{color:#4d6266;font-size:14px}}.scroll{{overflow:auto}}
table{{border-collapse:collapse;min-width:720px;width:100%;font-variant-numeric:tabular-nums;font-size:14px}}
th,td{{padding:8px 10px;text-align:right;border-bottom:1px solid #dbe3e2}}th{{background:#eaf1ef;color:#253f42}}
th:nth-child(2),td:nth-child(2){{text-align:left}}details{{padding:12px 0}}summary{{cursor:pointer;color:#18595b}}
a{{color:#086768}}@media(max-width:640px){{main{{padding:24px 14px 42px}}}}
</style></head><body><main>
<h1>Concentration-only fit</h1>
<p class="lead">After 2,000 Adam updates and an L-BFGS finish, the median concentration RMSE on corrected-noisy observations was
<strong>{finish[1]['noisy_rmse_mM']:.2f} mM for one current</strong> and <strong>{finish[3]['noisy_rmse_mM']:.2f} mM for three currents</strong>.</p>
<p>Against the paired clean fields, the final errors were {finish[1]['clean_rmse_mM']:.2f} and {finish[3]['clean_rmse_mM']:.2f} mM.
The observed clean-to-noisy differences were {noise1:.2f} and {noise3:.2f} mM RMS.</p>
<figure><img src="data:image/png;base64,{embedded}" alt="Concentration RMSE against noisy and clean fields by Adam update for one and three currents, with clean error at walls and in the interior. Numerical values follow."></figure>
<h2>Final concentration profiles for one material</h2>
<p>Material 77 ranked fourth of eight by three-current Adam RMSE. Each profile shows its final measured frame for one current. The lower panels show the signed error against the clean field.</p>
<figure><img src="data:image/png;base64,{profiles}" alt="Concentration along the cell at three applied currents for one material, with spatial error underneath each profile."></figure>
<h2>What was fitted?</h2>
<p>Each material and current count has its own concentration field network. The three-current fit shares the same network across that material’s three selected currents. The original 4,546-parameter tanh network uses three input coordinates and hidden widths of 44, 47 and 46. Its output reconstructs the concentration field. Training minimizes the bin-mean concentration misfit on every valid corrected-noisy observation. Only the concentration weights are updated.</p>
<p>All cases use the same eight validation material IDs ({", ".join(map(str, ids))}) and the benchmark’s native 290-position × 151-time grid. The one-current case uses the first selected current from its paired three-current case. The reported errors describe an in-sample field fit at the same positions and frames used for training. The paired clean movie is reserved for scoring. The dashed noise reference measures the observed discrepancy between clean and noisy data. A prediction can score below that reference when evaluated against the clean movie.</p>
<h2>Change during the L-BFGS finish</h2>
<p><a href="lbfgs_continuation/results.html">Follow the same fits for 500 additional L-BFGS iterations</a> to see how the clean-field error changes and how much remains at the walls.</p>
<p>The finish starts from each network’s final Adam weights and continues fitting the same corrected-noisy observations for up to 100 L-BFGS iterations.
Median additional training time was {finish[1]['train_seconds']:.2f} s for one current and {finish[3]['train_seconds']:.2f} s for three currents. The corresponding median numbers of objective evaluations were {finish[1]['closure_evaluations']:g} and {finish[3]['closure_evaluations']:g}.</p>
{finish_table(summary, finish)}
<p>Scoring both final fits on the identical first-current movie gives <strong>{paired_one:.2f} mM</strong> median RMSE for the one-current network and <strong>{paired_three:.2f} mM</strong> for the three-current network. <a href="paired_first_current.csv">Matched first-current measurements</a></p>
<h2>Adam checkpoints</h2>
<p>The initial learning rate of 0.001 followed a cosine schedule to 1% of its initial value across 2,000 updates. The 236-update checkpoint is part of this longer schedule. Training time covers synchronized optimization on a shared NVIDIA RTX 4090. Data loading, checkpoint scoring and file writes are excluded.</p>
<p class="note">RMSE values are in mM. The wall region comprises 29 bins at each end of the cell, and the interior comprises the other 232. Fit time is cumulative per material. Each entry is the median of eight individual scores.</p>
{result_table(summary, [236,500,1000,2000])}
<details><summary>Show all measured checkpoints</summary>{all_steps}</details>
<p><a href="measurements.csv">Adam measurements</a> · <a href="lbfgs_measurements.csv">L-BFGS measurements</a> · <a href="protocol.json">Adam protocol</a> · <a href="lbfgs_protocol.json">L-BFGS protocol</a> · <a href="concentration_fit.png">Download the figure</a></p>
</main></body></html>"""
    (ROOT / "results.html").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    results, adam_steps, materials = load_scores()
    end = load_finish(materials)
    figure = make_figure(results, adam_steps, end)
    make_html(results, adam_steps, materials, figure, end)
