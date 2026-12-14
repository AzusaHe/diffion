"""Build the standalone operando HTML from completed fits and native-pixel replays."""
import argparse
import csv
import hashlib
import json
from html import escape
from pathlib import Path
from statistics import mean, stdev

import numpy as np

if __package__:
    from .experimental290_figures import CELL_COLORS, COLORS, comparison_property_plot, cost_plot, property_plot, reference_scores
    from .experimental290_profiles import build_profile_grid
else:
    from experimental290_figures import CELL_COLORS, COLORS, comparison_property_plot, cost_plot, property_plot, reference_scores
    from experimental290_profiles import build_profile_grid


HERE = Path(__file__).resolve().parent
INPUTS = HERE / "experimental290_inputs"
RESULTS = HERE / "experimental290_results"
METHODS = {"nm": "Nelder–Mead", "cmaes": "CMA-ES", "bo": "Bayesian optimization", "jax": "JAX L-BFGS-B"}
NETWORKS = {"FNO": "fno", "CNN-MLP": "cnn_mlp", "Standard PINN": "standard_pinn"}
ORDER = ["FNO", "CNN-MLP", "Standard PINN", "Nelder–Mead", "CMA-ES", "Bayesian optimization", "JAX L-BFGS-B"]
METHOD_IDS = {**NETWORKS, **{name: slug for slug, name in METHODS.items()}}
DEFAULT_FIT = "jax-fno"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(value, precision=4):
    return "—" if value is None else f"{value:.{precision}g}"


def time_label(seconds):
    if seconds is None:
        return "—"
    if seconds == 0:
        return "0 s"
    if seconds < 1:
        return f"{seconds*1000:.3g} ms"
    if seconds >= 60:
        return f"{seconds/60:.3g} min"
    return f"{seconds:.3g} s"


def table(headers, rows, caption):
    hs = "".join(f'<th scope="col">{escape(str(h))}</th>' for h in headers)
    body = []
    for values in rows:
        if len(values) != len(headers):
            raise ValueError(f"Wrong number of columns in {caption}")
        first, *rest = map(str, values)
        body.append(f'<tr><th scope="row">{escape(first)}</th>'
                    + "".join(f"<td>{escape(s)}</td>" for s in rest) + "</tr>")
    return (f'<div class="scroll" tabindex="0" role="region" aria-label="{escape(caption)}"><table>'
            f'<caption class="sr">{escape(caption)}</caption><thead><tr>{hs}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def load_reference():
    ref = {"D": [], "t": []}
    with (INPUTS / "reference_points.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            name = {"D": "D", "t_plus": "t"}[row["property"]]
            ref[name].append(tuple(float(row[k]) for k in ("c_M", "value", "reported_error")))
    return ref


def add_score(row, case, reference, key, digest):
    path = RESULTS / "forward_profiles" / f"{case['case_id']}__{key}.json"
    score = read(path)
    count = (case["actual_frames"]-1) * case["retained_spatial_positions"]
    if row["input_sha256"] != digest or score["input_sha256"] != digest or score["n_measured"] != count:
        raise ValueError(f"Scoring cohort or input signature differs for {path.name}")
    np.testing.assert_allclose(row["theta"], score["theta"], rtol=0, atol=1e-12)
    if score["fit_rmse_m"] < 0 or not np.isfinite(score["fit_rmse_m"]):
        raise ValueError(f"Incomplete native score for {path.name}")
    with np.load(RESULTS / score["profile"], allow_pickle=False) as forward:
        model, observed = forward["prediction_m"], forward["observed_m"]
        if model.shape != observed.shape or model.size != count or not np.isfinite(model).all():
            raise ValueError(f"Forward solve did not cover the measured support for {path.name}")
        np.testing.assert_allclose(np.sqrt(np.mean((model-observed)**2)), score["fit_rmse_m"])
        row.update(min_prediction_m=float(model.min()), max_prediction_m=float(model.max()),
                   negative_points=int(np.count_nonzero(model < 0)))
    row.update(rmse_m=score["fit_rmse_m"], validation_s=score["evaluation_s"], profile=score["profile"],
               references=reference_scores(row["theta"], reference, case["observed_c_M"]))
    return row


def collect(case, neural, reference):
    case_id = case["case_id"]
    digest = hashlib.sha256((INPUTS / f"{case_id}.npz").read_bytes()).hexdigest()
    fitted = [v for v in neural if v["case_id"] == case_id]
    expected = {(m, i) for m, seeds in (("FNO", range(3)), ("CNN-MLP", range(3)), ("Standard PINN", [0])) for i in seeds}
    if len(fitted) != len(expected) or {(v["method"], v["seed"]) for v in fitted} != expected:
        raise ValueError(f"Missing experimental neural fits for {case_id}")
    rows = []
    for r in fitted:
        model = r["method"]
        row = dict(method=model, seed=r["seed"], theta=r["theta"], start="FNO" if model=="Standard PINN" else "direct",
                   seconds=r["total_s"], setup_s=r["checkpoint_load_s"] if "checkpoint_load_s" in r else None,
                   solver_s=r["fit_s"] if model=="Standard PINN" else r["inference_s"], calls=None,
                   training_s=r["training_s"], device=r["device"], status="500 Adam updates" if model=="Standard PINN" else "Frozen checkpoint",
                   input_sha256=r["input_sha256"], timed=r["timed"], field_c_rmse_m=(3*r["field_c_rmse_nd"] if model=="Standard PINN" else None))
        rows.append(add_score(row, case, reference, NETWORKS[model]+"_"+str(r["seed"]), digest))
    prior = next(row for row in rows if row["method"]=="FNO" and row["seed"]==0)
    for start in ("fno", "center"):
        for slug, model in METHODS.items():
            r = read(RESULTS / "numerical" / f"{case_id}__{slug}__{start}.json")
            np.testing.assert_allclose(r["theta0"], prior["theta"] if start=="fno" else np.full(8,.5), rtol=0, atol=1e-7)
            row = dict(method=model, seed=None, theta=r["theta"], start="FNO" if start=="fno" else "center",
                       seconds=r["time_s"]+(prior["seconds"] if start=="fno" else 0),
                       setup_s=r["compile_s"], solver_s=r["time_s"], calls=r["calls"],
                       training_s=prior["training_s"] if start=="fno" else 0, device="CPU",
                       status=r["stop_reason"], input_sha256=r["input_sha256"], optimizer_rmse_m=r["optimizer_rmse_m"],
                       timed="CPU optimizer plus upstream FNO preparation and inference when used; compilation and validation are separate.")
            rows.append(add_score(row, case, reference, slug+"__"+start, digest))
    return sorted(rows, key=lambda r: (r["start"]=="center", ORDER.index(r["method"]), r["seed"] or 0))


def name(row):
    return row["method"] + (" · center" if row["start"]=="center" else "")


def fit_key(row):
    return f"{METHOD_IDS[row['method']]}-{row['start'].lower()}"


def comparison(case_rows, reference):
    by_case = [{fit_key(row): row for row in rows} for _, rows in case_rows]
    keys = list(by_case[0])
    if len(keys) != 11 or any(set(fits) != set(keys) for fits in by_case):
        raise ValueError("Each experimental run must have the same eleven method and start combinations")

    options = []
    for method in ORDER:
        slug = METHOD_IDS[method]
        starts = [row["start"].lower() for row in by_case[0].values() if row["method"] == method]
        selected = " selected" if DEFAULT_FIT in (f"{slug}-{start}" for start in starts) else ""
        options.append(f'<option value="{slug}" data-starts="{" ".join(starts)}"{selected}>{escape(method)}</option>')

    step_labels = []
    for case, _ in case_rows:
        cell, step = case["cell"], case["step"]
        style = "solid" if step == 3 else "dashed"
        step_labels.append(f'<span><i style="border-top:3px {style} {CELL_COLORS[cell]}"></i>Cell {cell} · step {step}</span>')
    step_labels.append('<span><i class="reference-dot"></i>Independent PEO275 measurements</span>')

    panels = []
    for key in keys:
        fits = [(case, index[key]) for (case, _), index in zip(case_rows, by_case)]
        fits_table = []
        for case, row in fits:
            counts = row["references"]
            lo, hi = case["observed_c_M"]
            fits_table.append([f"Cell {case['cell']} · step {case['step']}", f"{case['signed_current_density_mA_cm2']:+.3f}",
                               f"{lo:.2f}–{hi:.2f}", number(row["rmse_m"], 5), time_label(row["seconds"]),
                               number(counts["D_relative"]), number(counts["t_rmse"]), number(counts["t_relative"]),
                               f"{counts['D_n']} / {counts['t_n']}"])
        scores = table(["Cell and step", "Current (mA/cm²)", "Observed c (mol/L)", "Concentration RMSE (mol/L)",
                        "Estimation time", "D reference L₂ (%)", "t₊ reference RMSE", "t₊ reference L₂ (%)",
                        "Reference points (D / t₊)"], fits_table, "Selected inverse method across five measured current steps")
        visible = "" if key == DEFAULT_FIT else " hidden"
        panels.append(f'''<div data-fit="{key}"{visible}>
        <div class="pair transport-pair"><figure><figcaption>Salt diffusivity, D(c)</figcaption>{comparison_property_plot(fits, reference, "D")}</figure>
        <figure><figcaption>Solvent-frame transference number, t₊(c)</figcaption>{comparison_property_plot(fits, reference, "t")}</figure></div>
        <h3>Fit and computation cost by current step</h3>{scores}</div>''')
    return "".join(options), "".join(step_labels), "".join(panels)


def scores_table(rows):
    values = []
    for row in rows:
        ref = row["references"]
        values.append([row["method"], row["start"], number(row["rmse_m"]), number(ref["D_relative"]),
                       number(ref["t_rmse"]), number(ref["t_relative"]), time_label(row["seconds"]), row["calls"] or "—",
                       number(row["min_prediction_m"])])
    return table(["Method", "Start", "Measured c RMSE (M)", "D reference L₂ (%)", "t₊ reference RMSE",
                  "t₊ reference L₂ (%)", "Estimation time", "Objective calls", "Lowest simulated c (M)"], values, "Measured field agreement, transport reference agreement and timing")


def legend(rows):
    methods = dict.fromkeys(row["method"] for row in rows)
    return '<div class="legend">' + "".join(f'<span><i style="background:{COLORS[m]}"></i>{escape(m)}</span>' for m in methods) + '</div>'


def times_table(rows):
    return table(["Method", "Start", "Device", "Forward inference or fit", "Estimation total",
                  "Model load or solver setup", "Common replay", "Prior training", "Stop condition"],
                 [[r["method"], r["start"], r["device"], time_label(r["solver_s"]), time_label(r["seconds"]),
                   time_label(r["setup_s"]), time_label(r["validation_s"]), time_label(r["training_s"]), r["status"]] for r in rows],
                 "Measured timing components by method")


def checkpoint_table(rows):
    vals = []
    for m in ("FNO","CNN-MLP"):
        fits = [r for r in rows if r["method"]==m]
        def stats(values):
            return f"{mean(values):.4g} ± {stdev(values):.2g}"
        vals.append([m, stats([r["rmse_m"] for r in fits]),
                     stats([r["references"]["D_relative"] for r in fits]),
                     stats([r["references"]["t_rmse"] for r in fits]),
                     stats([1000*r["seconds"] for r in fits])])
    return table(["Checkpoint family", "Measured c RMSE (M)", "D reference L₂ (%)", "t₊ reference RMSE", "Estimation (ms)"],
                 vals, "Mean and sample standard deviation across three independent trainings")


def panel(case, all_rows, ref, first):
    main = [r for r in all_rows if r["seed"] in (None,0) and r["start"]!="center"]
    center = [r for r in all_rows if r["start"]=="center"]
    shown = main + center
    best = min(main, key=lambda r:r["rmse_m"])
    cmin, cmax = case["observed_c_M"]
    pin = next(r for r in main if r["method"]=="Standard PINN")
    jac = next(r for r in main if r["method"]=="JAX L-BFGS-B")
    coeff = np.asarray(jac["theta"])
    at_bounds = int(np.count_nonzero((coeff <= 1e-6) | (coeff >= 1-1e-6)))
    with np.load(INPUTS / f"{case['case_id']}.npz", allow_pickle=False) as data:
        observed = data["native_c_nd"] * 3
        stationary_rmse = np.sqrt(np.mean((observed[1:] - observed[0])**2))
    quality = ("Published cell. The source reports normal impedance and no voltage divergence in this step." if first else
               f"Diagnostic run. The source flags voltage divergence. Reported bulk impedance: {escape(case['impedance_quality'])}.")
    infeasible = [r for r in shown if r["negative_points"]]
    flag = ('<p class="caution"><b>Negative simulated concentrations.</b> '
            + escape(", ".join(name(r) for r in infeasible))
            + f' produced physically infeasible values at measured sites, reaching {min(r["min_prediction_m"] for r in infeasible):.2f} mol/L. '
            + 'The concentration errors include these values without clipping.</p>') if infeasible else ""
    cid = escape(case["case_id"])
    return f"""<section class="case" id="{cid}"{"" if first else " hidden"}>
    <h2>Cell {case['cell']} · constant-current step {case['step']}</h2>
    <p class="quality">{quality}</p>
    <div class="facts"><span><b>{case['signed_current_density_mA_cm2']:+.3f}</b> mA/cm²</span>
    <span><b>{case['actual_frames']}</b> measured scans</span><span><b>{case['retained_spatial_positions']}</b> measured positions per scan</span>
    <span><b>{cmin:.2f}–{cmax:.2f}</b> mol/L observed</span></div>
    <h3>Transport estimates and cost</h3>
    <p>On this run, <b>{escape(best['method'])}</b> had the lowest common forward concentration error among the direct and FNO-start methods,
    <b>{number(best['rmse_m'])} mol/L</b>, at a measured estimation cost of <b>{time_label(best['seconds'])}</b>.
    The error uses {(case['actual_frames']-1)*case['retained_spatial_positions']:,} original concentration measurements after the initialization scan.
    Holding the first measured profile fixed over that period gives {number(stationary_rmse)} mol/L RMSE.</p>
    {scores_table(main)}
{flag}
    <p class="note">M denotes mol/L. Property agreement uses {best['references']['D_n']} independent diffusivity points and {best['references']['t_n']} transference-number points
    inside this run’s observed concentration range. Each point is weighted equally. These measurements have their own uncertainty.
    The FNO-start JAX fit ended with {at_bounds} of eight transport coefficients within 10⁻⁶ of their allowed limits.</p>
    <details><summary>Center-start numerical controls</summary>{scores_table(center)}</details>
    <div class="card"><h3>Recovered transport curves</h3>{legend(main)}
    <p class="note">Lines show the direct predictions and FNO-start refinements. Black points and bars are supplied PEO275 reference measurements and reported errors.</p>
    <div class="pair"><figure><figcaption>Salt diffusivity</figcaption>{property_plot(main,ref,(cmin,cmax),"D")}</figure>
    <figure><figcaption>Solvent-frame transference number</figcaption>{property_plot(main,ref,(cmin,cmax),"t")}</figure></div></div>
    <section class="card detail-cost"><h3>Time versus field error</h3><p class="note">Each point is a direct or FNO-start estimate. Lower left means less time and lower observed concentration error.</p>
    {legend(main)}{cost_plot(main)}</section>
    <details><summary>Timing components and stopping conditions</summary>{times_table(shown)}
    <p class="note">Estimation includes feature preparation and inference for learned starts, plus the refinement when used. A PINN fit also includes initial-field and velocity preparation.
    Solver setup measures compilation or warm-up in the run’s actual cache state. Shared checkpoint training, loading and post-fit forward scoring are separately reported.
    Parallel CPU workers can overlap in wall time.</p></details>
    <details><summary>Variation across noisy-trained checkpoints</summary><p>Three independently trained FNOs and three CNN-MLPs were evaluated.
    The main comparison uses the first checkpoint from each family and passes that same FNO estimate to every learned-start refinement. Values below are mean ± sample standard deviation across trainings.</p>
    {checkpoint_table(all_rows)}</details>
    <details><summary>Experimental inputs and PINN field fit</summary>
    <p>Nominal salt-to-EO ratio {case['nominal_r']:.2f}; electrolyte thickness {case['length_m']*1e6:.0f} µm. The first scan was {case['cp_first_last_s'][0]:.0f} s after current onset and the last was {case['cp_first_last_s'][1]:.0f} s after onset.
    The first profile averaged {case['initial_field_mean_M']:.3f} mol/L. The signed current was {case['signed_current_uA']:+.1f} µA.
    The model used |ι| = {case['model_iota']:.3f} and the detector coordinate was {'reflected' if case['x_reflected'] else 'retained'}.</p>
    <p>The directly trained PINN concentration field had RMSE {number(pin['field_c_rmse_m'])} mol/L on its binned training observations, including its initial frame.
    Its reported transport estimates above were evaluated with the common forward solver on native positive-time scans.</p>
    <p class="note">Measurement source: {escape(case['source'])}</p></details></section>"""


def build(destination):
    manifest = read(INPUTS / "manifest.json")
    neural = read(RESULTS / "neural_results.json")["rows"]
    reference = load_reference()
    cases = manifest["cases"]
    if len({c["case_id"] for c in cases}) != 5 or cases[0]["case_id"] != "cell_b_cp3":
        raise ValueError("Expected the five recorded constant-current steps, led by Cell B step 3")
    sections, options, summary, case_rows = [], [], [], []
    for i, case in enumerate(cases):
        rows = collect(case, neural, reference)
        case_rows.append((case, [row for row in rows if row["seed"] in (None, 0)]))
        sections.append(panel(case, rows, reference, first=i==0))
        options.append(f'<option value="{escape(case["case_id"])}">Cell {case["cell"]} · step {case["step"]} · {case["signed_current_density_mA_cm2"]:+.3f} mA/cm²</option>')
        summary.extend(dict(case_id=case["case_id"], **r) for r in rows)
    across = []
    for case in cases:
        data = {r["method"]: r for r in summary if r["case_id"]==case["case_id"] and r["start"]!="center" and r["seed"] in (0, None)}
        across.append([f"Cell {case['cell']} · step {case['step']}", *[f"{number(data[m]['rmse_m'])} / {time_label(data[m]['seconds'])}" for m in ORDER]])
    overview = table(["Experimental step", *ORDER], across, "Measured concentration RMSE (mol/L) and estimation time for each experimental run")
    case_rows.sort(key=lambda pair: (pair[0]["cell"], pair[0]["step"]))
    method_options, step_legend, selected_fits = comparison(case_rows, reference)
    profile_grid = build_profile_grid(case_rows, RESULTS, fit_key, DEFAULT_FIT)
    result = (HERE / "experimental290_template.html").read_text(encoding="utf-8")
    for token, value in (("__OPTIONS__", "".join(options)), ("__CASES__", "".join(sections)), ("__CROSS__", overview),
                         ("__METHOD_OPTIONS__", method_options), ("__STEP_LEGEND__", step_legend),
                         ("__SELECTED_FITS__", selected_fits), ("__PROFILE_GRID__", profile_grid),
                         ("__ARCHIVES__", "".join(f"<li>{escape(s)}</li>" for s in manifest["source_archives"]))):
        if result.count(token) != 1:
            raise ValueError(f"Missing or duplicated template marker {token}")
        result = result.replace(token, value)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix(".building.html")
    pending.write_text(result, encoding="utf-8")
    pending.replace(destination)
    scores = RESULTS / "scored_results.json"
    pending = scores.with_suffix(".building.json")
    pending.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    pending.replace(scores)
    print(f"{destination} · {len(cases)} measured CP records · {len(summary)} scored estimates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "Experimental_290_Benchmark.html")
    build(parser.parse_args().output)
