"""Compare curve and coefficient supervision on the established 300-material test cohort."""
import argparse
import base64
import csv
from hashlib import sha256
from html import escape
from itertools import product
import json
from pathlib import Path
from time import sleep

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cohort300_metrics import relative_t_error
from report import errors


HERE = Path(__file__).resolve().parent
OUT = HERE / "curve_loss_290_results"
DOMAINS = {"clean": "Clean", "gaussian_noisy": "Corrected Gaussian noise"}
MODELS = {"fno": "FNO", "conv_mlp": "CNN-MLP"}
OBJECTIVES = {"coefficient": "Coefficient loss", "curve": "Curve loss"}
METRICS = ("D_rel_L2_pct", "t_RMSE", "t_rel_L2_pct", "theta_RMSE", "curve_loss",
           "D_coefficient_RMSE", "t_coefficient_RMSE")
COSTS = ("train_s", "inference_ms_per_material")
SEEDS = (0, 1, 2)
N = 300
KEYS = ("domain", "currents", "architecture")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save_txt(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value, encoding="utf-8")
    temp.replace(path)


def save_csv(name, rows):
    if rows:
        path = OUT / name
        temp = path.with_suffix(".csv.tmp")
        with temp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)


def cohort():
    protocol = read_json(HERE / "cross_domain_290_results/protocol.json")
    path = HERE / "corrected_noisy_results/material_index.npz"
    if digest(path) != protocol["material_index_sha256"]:
        raise ValueError("The material index disagrees with the verified cross-domain benchmark.")
    with np.load(path) as z:
        test = np.flatnonzero(z["split"] == "test")
        ids, theta, currents = (z[key][test] for key in ("ids", "theta", "chosen"))
    assert len(set(ids)) == 389 == len(ids)
    with np.load(HERE / "fine_cv_double_500_300_results/clean__3__standard_center.npz") as z:
        np.testing.assert_array_equal(ids[:N], z["ids"])
        np.testing.assert_array_equal(currents[:N], z["current_indices"])
    with (HERE / "cross_domain_290_results/summary.csv").open(encoding="utf-8-sig", newline="") as f:
        refs = {(r["train_domain"], int(r["currents"]), r["architecture"], int(r["seed"])):r
                for r in csv.DictReader(f) if r["train_domain"] == r["test_domain"] and int(r["n_test"]) == N}
    assert len(refs) == 24
    return ids, theta, currents, refs


def load_predictions(path, ids, truth):
    with np.load(path) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        if "truth" in z:
            np.testing.assert_array_equal(z["truth"], truth.astype(z["truth"].dtype))
        lo, hi, pred = (z[k] for k in ("lo", "hi", "theta"))
    if pred.shape != (len(ids), 8) or lo.shape != ids.shape or hi.shape != ids.shape:
        raise ValueError(f"Unexpected shape at {path}")
    if not np.isfinite(pred).all() or not ((pred >= 0) & (pred <= 1)).all():
        raise ValueError(f"Invalid normalized prediction at {path}")
    return lo[:N], hi[:N], pred[:N]


def metrics(theta, true, lo, hi):
    d, t = errors(theta, true, lo, hi)
    t_rel = relative_t_error(t, true, lo, hi)
    squared = (theta.astype(np.float64) - true.astype(np.float64))**2
    theta_rmse, d_coef, t_coef = (np.sqrt(np.mean(a, axis=1)) for a in (squared, squared[:, :4], squared[:, 4:]))
    return dict(zip(METRICS, (d, t, t_rel, theta_rmse, (d/100)**2 + t**2, d_coef, t_coef)))


def get_baseline(domain, k, arch, seed):
    leaf = HERE / "trained_models/grid_290x151" / domain / f"{k}_current/seed_{seed}" / arch
    model = read_json(leaf / "manifest.json")
    assert (model["domain"], model["currents"], model["architecture"], model["seed"]) == (domain, k, arch, seed)
    assert model["training"]["loss"] == "MSE of eight normalized coefficients"
    assert model["checkpoint"]["sha256"] == digest(leaf / "best.pt")
    if domain == "gaussian_noisy":
        assert model["dataset"]["dataset_revision"] == "corrected_grid_native_v1"
    archive = HERE / model["files"]["predictions_from_benchmark_root"]
    if model["files"].get("predictions_sha256"):
        assert digest(archive) == model["files"]["predictions_sha256"]
    return archive, read_json(HERE / model["files"]["timing_from_benchmark_root"]), model


def collect():
    ids, truth, currents, reference = cohort()
    runs, materials = [], []
    for domain, k, arch, seed in product(DOMAINS, (1, 3), MODELS, SEEDS):
        key = dict(domain=domain, currents=k, architecture=arch)
        archive, original, model = get_baseline(domain, k, arch, seed)
        base_lo, base_hi, base_theta = load_predictions(archive, ids, truth)
        sources = [("coefficient", original, base_theta, archive)]
        new_path = OUT / f"seed{seed}" / f"{domain}__{k}__{arch}.npz"
        metadata = new_path.with_suffix(".json")
        if metadata.is_file() and new_path.is_file():
            new = read_json(metadata)
            reference_manifest = HERE / "trained_models/grid_290x151" / domain / f"{k}_current/seed_{seed}" / arch / "manifest.json"
            # Git can change only the line endings of the original Windows manifest.
            # Check the recorded digest against both checkout representations.
            canonical = reference_manifest.read_bytes().replace(b"\r\n", b"\n")
            assert new["baseline_manifest_sha256"] in {
                sha256(canonical).hexdigest(),
                sha256(canonical.replace(b"\n", b"\r\n")).hexdigest(),
            }
            assert new["curve_points"] == 301 and new["objective"] == "observed_curve_D_relative_L2_squared_plus_t_MSE_v1"
            assert new["tf32"] is False
            if domain == "gaussian_noisy":
                assert new["input_sha256"] == model["dataset"]["input_sha256"]
            lo, hi, pred = load_predictions(new_path, ids, truth)
            np.testing.assert_array_equal(base_lo, lo)
            np.testing.assert_array_equal(base_hi, hi)
            for field in ("domain", "currents", "architecture", "seed", "n_train", "n_val", "n_test",
                          "parameters", "epochs", "batch_size", "n_space", "n_time", "optimizer",
                          "learning_rate", "weight_decay", "test_repeats", "test_batch"):
                if new[field] != original[field]:
                    raise ValueError(f"{new_path}: incomparable {field}")
            np.testing.assert_allclose(new["input_rms"], original["input_rms"], rtol=1e-5, atol=0)
            sources.append(("curve", new, pred, new_path))
        per_run = {}
        for objective, info, pred, score_path in sources:
            values = metrics(pred, truth[:N], base_lo, base_hi)
            per_run[objective] = values
            stats = {m:float(np.median(v)) if m != "curve_loss" else float(np.mean(v)) for m,v in values.items()}
            if objective == "coefficient":
                ref = reference[domain, k, arch, seed]
                # Cross-domain controls replayed the saved model and verified its archived predictions.
                np.testing.assert_allclose([stats["D_rel_L2_pct"], stats["t_RMSE"]],
                                           [float(ref["D_median_pct"]), float(ref["t_median_rmse"])],
                                           rtol=1e-4, atol=1e-7)
            runs.append(dict(**key, seed=seed, objective=objective, n_test=N, **stats,
                             train_s=info["train_s"], inference_ms_per_material=1000*info["test_s"]/len(ids),
                             parameters=info["parameters"], best_epoch=info["best_epoch"],
                             predictions=score_path.relative_to(HERE).as_posix(),
                             predictions_sha256=digest(score_path)))
        if "curve" in per_run:
            for i, mid in enumerate(ids[:N]):
                row = dict(**key, seed=seed, material_id=int(mid),
                           current_indices=" ".join(str(x) for x in currents[i,:k]),
                           observed_c_min=float(base_lo[i]), observed_c_max=float(base_hi[i]))
                for objective in OBJECTIVES:
                    for m in METRICS:
                        row[f"{m}_{objective}"] = float(per_run[objective][m][i])
                materials.append(row)
    return runs, materials


def summarize(runs, materials):
    summary, paired = [], []
    for domain, k, arch in product(DOMAINS, (1, 3), MODELS):
        key = dict(domain=domain, currents=k, architecture=arch)
        selected = [r for r in runs if all(r[t] == v for t,v in key.items())]
        model_runs = {o:{r["seed"]:r for r in selected if r["objective"] == o} for o in OBJECTIVES}
        seeds = sorted(model_runs["curve"])
        if not seeds:
            continue
        for objective, by_seed in model_runs.items():
            row = dict(**key, objective=objective, seeds=len(seeds), n_test=N)
            for m in (*METRICS, *COSTS):
                a = [by_seed[s][m] for s in seeds]
                row[f"{m}_mean"] = float(np.mean(a))
                row[f"{m}_sd"] = float(np.std(a, ddof=1)) if len(a)>1 else None
            summary.append(row)
        selected_mat = [r for r in materials if all(r[t] == v for t,v in key.items())]
        ordered = sorted(selected_mat, key=lambda r:(r["seed"], r["material_id"]))
        mids = np.array([r["material_id"] for r in ordered]).reshape(len(seeds), N)
        assert np.unique(mids).size == N and np.all(mids == mids[0])
        row = dict(**key, seeds=len(seeds), n_test=N)
        wins = {}
        for m in METRICS:
            delta = np.array([r[f"{m}_curve"] - r[f"{m}_coefficient"] for r in ordered]).reshape(len(seeds), N)
            per_material = delta.mean(axis=0)
            wins[m] = per_material < 0
            row[f"{m}_materials_improved"] = int(wins[m].sum())
            row[f"{m}_median_paired_delta"] = float(np.median(per_material))
        row["both_main_metrics_improved"] = int(np.sum(wins["D_rel_L2_pct"] & wins["t_RMSE"]))
        paired.append(row)
    return summary, paired


def draw(summary, destination):
    colors = {"coefficient":"#75819B", "curve":"#007C76"}
    names = [(k,a) for k in (1,3) for a in MODELS]
    lookup = {(r["domain"], r["currents"], r["architecture"], r["objective"]):r for r in summary}
    with plt.rc_context({"font.size":11, "axes.spines.right":False, "axes.spines.top":False}):
        fig, axes = plt.subplots(2,2,figsize=(12,7), sharey="col", layout="constrained")
        for row, (domain, title) in enumerate(DOMAINS.items()):
            for col, (m, label) in enumerate((("D_rel_L2_pct","D relative L2 (%)"),("t_RMSE","Transference RMSE"))):
                ax = axes[row,col]
                for j, (k,a) in enumerate(names):
                    for offset, objective in ((-.19,"coefficient"),(.19,"curve")):
                        r = lookup.get((domain,k,a,objective))
                        if r:
                            ax.bar(j+offset, r[f"{m}_mean"], width=.34, color=colors[objective], zorder=3)
                            if r[f"{m}_sd"] is not None:
                                ax.errorbar(j+offset, r[f"{m}_mean"], yerr=r[f"{m}_sd"], fmt="none",
                                            color="#243239", capsize=3.5, linewidth=1.1, zorder=4)
                ax.set_title(f"{title}  ·  {label}", loc="left", fontweight="bold", fontsize=12)
                ax.set_ylim(bottom=0)
                ax.set_xticks(np.arange(4), [f"{MODELS[a]}\n{k} current"+("s" if k>1 else "") for k,a in names])
                ax.set_xlim(-.55,3.55)
                ax.tick_params(axis="both", length=0)
                ax.grid(axis="y", color="#DBE4E3", linewidth=.7)
                ax.spines["left"].set_visible(False)
                ax.spines["bottom"].set_color("#BAC8C6")
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(facecolor=colors[o], label=n) for o,n in OBJECTIVES.items()],
                   loc="outside lower center", ncols=2, frameon=False)
        temp = destination.with_suffix(".tmp")
        fig.savefig(temp, format="png", dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        temp.replace(destination)


def fmt(value, m):
    precision = 2 if m in ("D_rel_L2_pct", "t_rel_L2_pct","train_s") else 4
    return f"{value:.{precision}f}"


def with_sd(r, m):
    value, sd = r[f"{m}_mean"], r[f"{m}_sd"]
    return fmt(value,m) + (f" ± {fmt(sd,m)}" if sd is not None else "")


def table(headers, rows):
    labels = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{labels}</tr></thead><tbody>{body}</tbody></table></div>'


def build_html(runs, summary, paired):
    done = sum(r["objective"] == "curve" for r in runs)
    group = lambda r:(r["domain"],r["currents"],r["architecture"])
    def cells(r):
        d,k,a = group(r)
        return [DOMAINS[d],k,MODELS[a]]
    filled = {(*group(r),r["objective"]):r for r in summary}
    comparison = []
    for row in paired:
        b, c = [filled[(*group(row),o)] for o in OBJECTIVES]
        comparison.append([*cells(row), row["seeds"], with_sd(b,METRICS[0]),with_sd(c,METRICS[0]),
                           with_sd(b,METRICS[1]),with_sd(c,METRICS[1])])
    heading = ["Observations","Currents","Network"]
    accuracy = table([*heading,"Paired runs","D, coeff. (%)","D, curve (%)","t₊, coeff. RMSE","t₊, curve RMSE"],comparison)
    paired_table = table([*heading,"Paired runs","D improved / 300","t₊ improved / 300","Both improved / 300"],
                         [[*cells(r),r["seeds"],r["D_rel_L2_pct_materials_improved"],r["t_RMSE_materials_improved"],
                           r["both_main_metrics_improved"]] for r in paired])
    aux = table([*heading,"Loss","t₊ rel. L2 (%)","θ RMSE","D coeff. RMSE","t₊ coeff. RMSE","Mean curve loss"],
                [[*cells(r),OBJECTIVES[r["objective"]],*[with_sd(r,m) for m in
                  ("t_rel_L2_pct","theta_RMSE","D_coefficient_RMSE","t_coefficient_RMSE","curve_loss")]] for r in summary])
    costs = table([*heading,"Loss","Training (s)","Inference (ms/material)"],
                  [[*cells(r),OBJECTIVES[r["objective"]],*[with_sd(r,m) for m in COSTS]] for r in summary])
    section = ""
    if summary:
        png = base64.b64encode((OUT/"comparison.png").read_bytes()).decode()
        section = f'<figure><img src="data:image/png;base64,{png}" alt="Coefficient and curve-supervised models compared on test-set diffusivity relative L2 and transference RMSE."><figcaption>Each bar averages the matched runs’ 300-material medians. Whiskers show one sample standard deviation across those runs when two or more runs are available.</figcaption></figure>'
    progress = f"{done} of 24 curve-loss fits complete."
    if done < 24:
        progress += " Figures and tables cover completed fits and their matching coefficient-loss runs."
    complete_groups = [r for r in paired if r["seeds"]==3]
    finding = ""
    if complete_groups:
        count = len(complete_groups)
        counts = {}
        for m in (*METRICS[:2], "theta_RMSE", "curve_loss"):
            counts[m] = sum(filled[(*group(r),"curve")][f"{m}_mean"] < filled[(*group(r),"coefficient")][f"{m}_mean"] for r in complete_groups)
        finding = (f"<p>Among {count} conditions with all three paired runs, curve supervision lowered median "
                   f"diffusivity error in <b>{counts['D_rel_L2_pct']}/{count}</b>, transference RMSE in "
                   f"<b>{counts['t_RMSE']}/{count}</b>, and coefficient RMSE in <b>{counts['theta_RMSE']}/{count}</b>. "
                   f"The mean combined curve loss decreased in <b>{counts['curve_loss']}/{count}</b>.</p>")
    downloads = ' · '.join(f'<a href="{fname}">{text}</a>' for fname,text in (
        ("comparison.png","Download figure"),("summary.csv","Replicate summaries"),("paired.csv","Material improvement counts"),
        ("by_seed.csv","Individual run scores and source archives"),("paired_materials.csv","Paired material scores"),
        ("training_history.html","Training and validation curves"),("independent_audit.json","Independent loss audit"),
        ("heldout_replay.json","Held-out prediction replay"))
        if (OUT/fname).is_file())
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Curve versus coefficient supervision · 290-grid test</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f7f6;color:#1c3335;font:16px/1.5 system-ui,sans-serif}}
main{{max-width:1180px;margin:auto;padding:38px 30px 56px}}h1{{font-size:clamp(29px,4vw,46px);line-height:1.1;margin:4px 0 13px}}
h2{{line-height:1.2;margin:31px 0 8px}}p{{max-width:94ch;margin:8px 0 12px}}.note,figcaption{{font-size:14px;color:#41605e}}
figure{{margin:15px 0 18px;padding:12px;background:white;border:1px solid #d6e1df}}img{{display:block;width:100%;height:auto}}
a{{color:#00695f}}.scroll{{overflow:auto}}table{{border-collapse:collapse;min-width:720px;width:100%;font-size:14px;background:#fff}}
th,td{{text-align:right;padding:8px;border-bottom:1px solid #dae6e2;font-variant-numeric:tabular-nums}}
th{{background:#e4efeb}}td:first-child,th:first-child,td:nth-child(3),th:nth-child(3){{text-align:left;white-space:nowrap}}
summary{{font-weight:650;cursor:pointer}}details{{margin:18px 0}}</style></head><body><main>
<h1>Curve versus coefficient supervision</h1>
<p>FNO and CNN-MLP recover diffusivity <i>D</i>(<i>c</i>) and transference <i>t</i><sub>+</sub>(<i>c</i>) on the same 300 held-out materials. Each model trains and tests on clean or corrected Gaussian-noisy observations at 290 × 151, with one or three currents.</p>
<p class="note">{progress}</p>{finding}
<h2>Accuracy on the observed concentration range</h2>{section}{accuracy}
<h2>How often did a material improve?</h2>
<p>For each material, average the error across the matched training runs for each objective. Count a win when curve supervision gives a lower error. The last column counts materials where both properties improved.</p>{paired_table}
<h2>Coefficient recovery and secondary curve metrics</h2>
<p>θ RMSE covers the eight normalized coefficients. The next two columns score the four diffusivity and four transference coefficients separately. Relative transference error divides by the true transference curve norm of each material. The last column averages the training-style curve objective over all 300 test materials. The other accuracy columns use material medians.</p>{aux}
<h2>Computation cost</h2>
<p>Training is the recorded time for a single 100-epoch fit, averaged across matched runs. Throughput is the batched inference time on the full 389-material held-out split divided by 389. Input preparation is separate. Timings were recorded in the respective training campaigns.</p>{costs}
<h2>Training and evaluation</h2>
<p>Both objectives used the same 1,402 training materials, 156 validation materials, 100 epochs, batches of 64 and AdamW with a learning rate of 0.001 and weight decay of 0.01. Cosine annealing ran after every optimizer step. The checkpoint with the lowest validation value of each model’s own training objective supplied its test predictions.</p>
<p>The reference objective averages squared error across the eight normalized Bernstein coefficients. Curve supervision reconstructs both properties from those coefficients and minimizes squared fractional relative L2 error for diffusivity plus transference MSE, with equal weight per material.</p>
<p>Scores use 301 equally spaced concentrations across each material’s observed interval, clipped to the 0–6 mol/L property domain. One-current bounds use the selected current alone. Three-current bounds cover all three observations and can span a wider interval. Corrected-noisy bounds use valid cells in the supplied 290 × 151 observations. Compare the two objectives within a fixed current count and observation domain to keep the scored interval identical.</p>
<p>Measured errors use the first 300 materials of the published 389-material test split. Both objectives share the material IDs, observed bounds and selected currents. Mean ± SD describes independently initialized training runs and their seed-matched controls. Materials appear once per run.</p>
<p>{downloads}</p></main></body></html>"""


def build(require_complete=False):
    OUT.mkdir(exist_ok=True)
    runs, materials = collect()
    done = len(runs)-24
    if require_complete and done != 24:
        raise RuntimeError(f"{done}/24 curve fits complete")
    summary, paired = summarize(runs, materials)
    save_csv("by_seed.csv", runs)
    save_csv("paired_materials.csv", materials)
    save_csv("summary.csv", summary)
    save_csv("paired.csv", paired)
    if summary:
        draw(summary, OUT / "comparison.png")
    save_txt(OUT/"comparison.html", build_html(runs, summary, paired))
    print(f"Scored 24 coefficient controls and {done}/24 curve-loss fits on the matched {N} materials.", flush=True)
    return done


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--watch", action="store_true", help="Refresh after each new fit until all 24 fits are complete.")
    args = parser.parse_args()
    if args.watch:
        last_count = -1
        while last_count < 24:
            marker_count = sum(p.with_suffix(".npz").is_file() for p in OUT.glob("seed[012]/*.json"))
            if marker_count != last_count:
                last_count = build()
            if last_count < 24:
                sleep(20)
    else:
        build(args.require_complete)
