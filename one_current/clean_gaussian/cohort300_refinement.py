"""Summarize complete, matched-cohort PINN and numerical solver fits."""

import base64
import csv
import gzip
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

import numpy as np

if __package__:
    from .cohort300_metrics import relative_t_error
    from .report import errors
else:
    from cohort300_metrics import relative_t_error
    from report import errors


HERE = Path(__file__).resolve().parent
DOMAINS = {"clean": "Clean", "gaussian_noisy": "Corrected Gaussian"}
METHODS = {
    "standard": "Standard PINN",
    "correction_w001": "Data-first + correction · w = 0.01",
    "correction_w1": "Data-first + correction · w = 1",
    "correction_w100": "Data-first + correction · w = 100",
}
SOLVERS = {"lbfgs": "L-BFGS-B", "nm": "Nelder–Mead", "cmaes": "CMA-ES", "bo": "Bayesian optimization"}
STARTS = {"center": "Center", "fno": "FNO", "fno_ttt": "FNO + TTT",
          "fno_derivatives": "Derivative-input FNO", "mlp": "MLP", "mlp_ttt": "MLP + TTT"}
SCORES = ["D error (%)", "t₊ RMSE", "t₊ relative L₂ (%)"]


def valid_revision(row):
    return row["dataset_revision"] == {"clean": "original_clean", "gaussian_noisy": "corrected_grid_native_v1"}[row["domain"]]


def curve_scores(d_error, t_error):
    return [format(d_error, ".3f" if abs(d_error) >= 0.001 else ".3g"),
            format(t_error, ".5f" if abs(t_error) >= 0.00001 else ".3g")]


def solver_card(heading, note, records):
    """Use the cohort medians at source precision and pair only available current counts."""
    series = {}
    for group, start, count, d, t, t_relative, initial in records:
        label = f"{group} · {start}"
        item = series.setdefault((group, start), dict(group=group, label=label, values={}))
        if count not in (1, 3) or count in item["values"]:
            raise ValueError(f"Duplicate or unexpected current count for {heading} / {label}")
        scores = [d, t, t_relative] + [p[k] for p in initial for k in ("d", "t", "t_relative")]
        if not initial or any(not isfinite(value) or value < 0 for value in scores):
            raise ValueError(f"Invalid cohort median for {heading} / {label}")
        values = {"d": (d, None), "t": (t, None), "t_relative": (t_relative, None)}
        if len(initial) == 1:
            values["initial"] = {k: initial[0][k] for k in ("d", "t", "t_relative")}
        else:
            values["starts"] = initial
        item["values"][count] = values
    return dict(heading=heading, note=note, series=list(series.values()))


def paired_section(key, title, intro, descriptors, metrics, records, notes, cards=None):
    """Display the two current selections beside one another for the same setup."""
    pairs = {}
    for labels, count, values in records:
        by_count = pairs.setdefault(labels, {})
        if count in by_count or count not in (1, 3) or len(values) != len(metrics):
            raise ValueError(f"Unexpected result for {key}: {labels} / {count}")
        by_count[count] = values
    missing = ["—"] * len(metrics)
    return dict(id=key, title=title, intro=intro, notes=notes, cards=cards or [],
                columns=descriptors + [f"{k} current{'s' if k == 3 else ''} · {m}" for k in (1, 3) for m in metrics],
                rows=[[*labels, *arms.get(1, missing), *arms.get(3, missing)] for labels, arms in pairs.items()])


def archived_pinns(expected):
    """The original FNO + TTT control used smaller input fields than the newer control."""
    groups = defaultdict(list)
    with (HERE / "fine_cv_300_all_weights_materials.csv").open(encoding="utf-8", newline="") as source:
        for r in csv.DictReader(source):
            if r["domain"] == "clean" and r["start"] == "fno_ttt":
                count, mid = int(r["currents"]), int(r["material_id"])
                choices = list(map(int, r["current_indices"].split()))
                if choices != expected[mid][:count] or int(r["total_PINN_updates"]) != 500:
                    raise ValueError("Archived clean PINN current selection or update budget changed")
                groups[r["method"], count].append((mid, float(r["D_pct_500"]), float(r["t_rmse_500"]), float(r["pipeline_s"])))
    for (method, count), values in groups.items():
        ids, d, t, times = zip(*values)
        if len(ids) != 300 or set(ids) != set(expected):
            raise ValueError("Archived PINN materials differ from the matched cohort")
        yield method, count, median(d), median(t), mean(times)


def pinn_section(db, expected, archived=None, relative_by_archive=None):
    if archived is None:
        archived = list(archived_pinns(expected))
    if relative_by_archive is None:
        if __package__:
            from .cohort300_pinn_plots import pinn_cards
        else:
            from cohort300_pinn_plots import pinn_cards
        relative_by_archive = pinn_cards(db, expected, archived)["relative_by_archive"]
    bank = db["transport290"]
    source = gzip.decompress(base64.b64decode(bank["materials_gz"])).decode("utf-8")
    condition_ids = defaultdict(list)
    for r in csv.DictReader(io.StringIO(source)):
        if r["experiment"] == "PINN":
            condition_ids[r["domain"], int(r["currents"]), r["method"], r["start"], int(r["anchor"])].append(int(r["material_id"]))
    records = []
    for r in bank["rows"]:
        if r["experiment"] != "PINN" or not valid_revision(r):
            continue
        domain, count, method, start, anchor = (r[k] for k in ("domain", "currents", "method", "start", "anchor"))
        ids = condition_ids[domain, count, method, start, anchor]
        s = r["subsets"]["300"]
        if ids != list(expected) or r["n_test"] != 300 or s["n"] != 300 or r["pinn_updates"] != 500:
            raise ValueError("Incomplete or mismatched 500-update PINN condition")
        name = STARTS[start] + (" · 290 × 151" if start != "center" else "")
        labels = (DOMAINS[domain], METHODS[method], name, "Own start" if anchor else "Off")
        relative = relative_by_archive[r["result"]][0]
        records.append((labels, count, curve_scores(s["D"], s["t"]) + [f"{relative:.4g}", f"{r['pipeline_s_per_material']:.3f}"]))
    for method, count, d, t, elapsed in archived:
        labels = ("Clean", METHODS[method], "FNO + TTT · 20 × 13", "Off")
        folder = "fine_cv_correction_w001_results" if method == "correction_w001" else "fine_cv_double_500_300_results"
        relative = relative_by_archive[f"{folder}/clean__{count}__{method}_fno_ttt"][0]
        records.append((labels, count, curve_scores(d, t) + [f"{relative:.4g}", f"{elapsed:.3f}"]))
    method_order = list(METHODS.values())
    records.sort(key=lambda rec: (rec[0][0], method_order.index(rec[0][1]), rec[0][2], rec[0][3]))
    return paired_section(
        "pinn290", "PINN refinement",
        "Each fit uses 290 × 151 observations and 500 PINN updates. The standard PINN trains the fields and material properties together. Data-first fits the fields for 236 updates, trains them jointly with the properties for 139, then trains the corrections and properties for 125.",
        ["Observations", "Method", "Start", "Curve anchor"], SCORES + ["Time (s)"], records,
        ["The observation weight w applies during the correction stage. An active anchor penalizes changes to the two property curves from their own initial values.",
         "Times are mean seconds per material for initialization and refinement. FNO + TTT includes up to 150 upstream adaptation updates. Each configuration has one fit per material."])


@dataclass
class NumericalFit:
    grid: str
    domain: str
    method: str
    start: str
    currents: int
    d: float
    t: float
    t_relative: float
    median_calls: float
    seconds: float
    protocol: str
    starting_errors: list
    start_grid: str = ""
    timed_stages: str = "Start + fit"
    mean_calls: float | None = None
    converged: int | None = None
    chart_start: str = ""
    budget: str = ""
    device: str = "CPU solver"
    shared_seconds: float | None = None
    setup_seconds: float | None = None
    timing_scope: str = ""


def derivative_free_budget(limit):
    return f"Up to {limit} objective calls or 300 s per material. Stops at concentration RMSE ≤ 10⁻⁴ M or optimizer termination."


def numerical_timing_scope(start):
    stages = "CPU optimization" if start == "center" else "Learned initialization plus CPU optimization"
    return f"{stages}. Worker compilation and data preparation are excluded."


def median_relative_t(rmse, truth, lo, hi):
    return float(np.median(relative_t_error(rmse, truth, lo, hi)))


def derivative_free_fits(study, expected, truth):
    if study["ids"] != list(expected):
        raise ValueError("Derivative-free solvers use a different test cohort")
    for r in study["conditions"]:
        if not valid_revision(r):
            continue
        domain, count, method, start = (r[k] for k in ("domain", "currents", "optimizer", "start"))
        lo, hi = np.asarray(study["cohorts"][f"{domain}__{count}"]).T
        fits = study["after"][f"{domain}__{count}__{method}_{start}"]
        if r["n_test"] != 300 or len(fits) != 300:
            raise ValueError("Incomplete derivative-free condition")
        d, t = (median(fit[column] for fit in fits) for column in (0, 1))
        if not (isclose(d, r["refined_D_median_pct"]) and isclose(t, r["refined_t_median_rmse"])):
            raise ValueError("Derivative-free summary disagrees with matched material scores")
        before = study["before"][f"{domain}__{count}__{start}"]
        if len(before) != len(fits):
            raise ValueError("Unmatched derivative-free starting points")
        d0, t0 = (median(row[column] for row in before) for column in (0, 1))
        if not (isclose(d0, r["initial_D_median_pct"]) and isclose(t0, r["initial_t_median_rmse"])):
            raise ValueError("Initial derivative-free errors differ from the matched per-material scores")
        rel_final = median_relative_t([v[1] for v in fits], truth, lo, hi)
        rel_initial = median_relative_t([v[1] for v in before], truth, lo, hi)
        yield NumericalFit("290 × 151", domain, SOLVERS[method], STARTS[start], count, d, t, rel_final,
                           r["median_evaluations"], r["pipeline_s_per_material"],
                           f"{r['solver_cells']} cells · {r['evaluation_limit']} calls",
                           [dict(label=STARTS[start], d=d0, t=t0, t_relative=rel_initial)],
                           start_grid=r["initialization_grid"].replace("x", " × "),
                           mean_calls=mean(fit[4] for fit in fits),
                           budget=derivative_free_budget(r["evaluation_limit"]),
                           shared_seconds=r["shared_prior_training_s"], setup_seconds=r["prior_validation_search_s"],
                           timing_scope=numerical_timing_scope(start))


def coarse_fits(db, expected, truth):
    for r in db["runs"].values():
        if r["domain"] != "clean" or r["n"] != 300 or r["family"] != "Numerical optimization":
            continue
        method, start = r["slug"].split("_", 1)
        obs = r["observations"]
        if [o[0] for o in obs] != list(expected):
            raise ValueError("Earlier numerical solver uses a different cohort")
        d, t = (median(o[column] for o in obs) for column in (1, 2))
        # physics_runs.starts aligns the parent predictions, clips their eight coefficients,
        # and passes the resulting vector to each optimizer.
        theta0 = np.full(truth.shape, 0.5)
        if start != "center":
            parent = db["runs"][f"clean__{r['count']}__{start}"]["observations"][:len(obs)]
            if [o[0] for o in parent] != list(expected):
                raise ValueError("Unmatched learned starts for the clean 20 × 13 numerical solver")
            theta0 = np.clip(np.asarray([o[5:] for o in parent]), 1e-6, 1 - 1e-6)
        lo, hi = [o[3] for o in obs], [o[4] for o in obs]
        d0, t0 = errors(theta0, truth, lo, hi)
        rel_initial = median_relative_t(t0, truth, lo, hi)
        rel_final = median_relative_t([o[2] for o in obs], truth, lo, hi)
        name = "Complex-step L-BFGS-B" if method == "lbfgs" else SOLVERS[method]
        # The HTML stores the median. The companion fit archive also records every call count.
        mean_calls = None
        archive = HERE / "results" / f"clean__{r['count']}__{r['slug']}.npz"
        if archive.is_file():
            with np.load(archive, allow_pickle=False) as data:
                if list(data["ids"]) != list(expected) or not isclose(median(data["evals"]), r["meta"]["median_evals"]):
                    raise ValueError(f"Coarse numerical call counts disagree with {archive.name}")
                mean_calls = float(np.mean(data["evals"]))
        budget = ("Up to 150 iterations or 220 value/gradient calls. ftol = 10⁻¹¹, gtol = 10⁻⁵, 20 line-search steps."
                  if method == "lbfgs" else derivative_free_budget(35 if method == "bo" else 500))
        yield NumericalFit("20 × 13", "clean", name, STARTS[start], r["count"], d, t, rel_final,
                           r["meta"]["median_evals"], r["per_s"], f"40 cells · {r['meta']['budget']}",
                           [dict(label=STARTS[start], d=float(np.median(d0)), t=float(np.median(t0)), t_relative=rel_initial)],
                           start_grid="20 × 13" if start != "center" else "", mean_calls=mean_calls, budget=budget,
                           shared_seconds=r["training"], setup_seconds=r["tuning"], timing_scope=numerical_timing_scope(start))


def local_jax_fits(study, expected, truth):
    materials = defaultdict(dict)
    if study.get("materials_gz"):
        records = gzip.decompress(base64.b64decode(study["materials_gz"])).decode("utf-8")
        for case in csv.DictReader(io.StringIO(records)):
            by_id = materials[case["domain"], int(case["currents"]), case["start"]]
            mid = int(case["material_id"])
            if mid in by_id:
                raise ValueError(f"Repeated local JAX material {mid}")
            by_id[mid] = case
    for r in study.get("rows", []):
        if r["n_test"] != 300 or r["subsets"]["300"]["n"] != 300:
            raise ValueError("Incomplete local JAX condition")
        by_id = materials[r["domain"], r["currents"], r["start"]]
        if set(by_id) != set(expected):
            raise ValueError("Local JAX scores do not cover the matched material IDs")
        cases = [by_id[mid] for mid in expected]
        lo, hi = ([float(case[key]) for case in cases] for key in ("observed_c_min", "observed_c_max"))
        t0, t = ([float(case[key]) for case in cases] for key in ("initial_t_rmse", "t_rmse"))
        if not (isclose(median(t0), r["initial_t_median_rmse"]) and isclose(median(t), r["t_median_rmse"])):
            raise ValueError("Local JAX property errors disagree with the condition summary")
        rel_initial = median_relative_t(t0, truth, lo, hi)
        rel_final = median_relative_t(t, truth, lo, hi)
        evaluations = [int(case["evaluations"]) for case in cases]
        if median(evaluations) != r["median_evaluations"]:
            raise ValueError("Local JAX function-call counts disagree with the condition summary")
        yield NumericalFit("290 × 151", r["domain"], "Local JAX L-BFGS-B", STARTS[r["start"]], r["currents"],
                           r["D_median_pct"], r["t_median_rmse"], rel_final, r["median_evaluations"],
                           r["mean_fit_s"] + r["mean_FNO_inference_s"],
                           "580 cells · 16 substeps · 500 iterations",
                           [dict(label=STARTS[r["start"]], d=r["initial_D_median_pct"], t=r["initial_t_median_rmse"],
                                 t_relative=rel_initial)],
                           start_grid="290 × 151" if r["start"] == "fno" else "", converged=r["converged"],
                           mean_calls=mean(evaluations),
                           budget="Up to 500 iterations, 2,000 value/gradient calls or 600 s per material. ftol = 10⁻¹², gtol = 10⁻⁹.",
                           device=study.get("protocol", {}).get("device", "CPU solver"),
                           shared_seconds=r.get("shared_training_s", 0. if r["start"] == "center" else None), setup_seconds=0.,
                           timing_scope=numerical_timing_scope(r["start"]) + " Per-material wall times include CPU contention from concurrent fits.")


def archived_jax_fits(study, native_prior_seconds):
    if any("t_median_relative_pct" not in r for r in study.get("rows", [])):
        # Older full HTMLs embed the same imported fits with fewer score fields.
        stored = json.loads((HERE / "zirong_jax_results/summary.json").read_text(encoding="utf-8"))
        if stored["commit"] != study["commit"] or len(stored["rows"]) != len(study["rows"]):
            raise ValueError("Stored JAX scores do not match the published branch archive")
        for old, new in zip(study["rows"], stored["rows"]):
            for key, value in old.items():
                latest = new[key]
                if key == "starting_errors":
                    latest = [{k: item[k] for k in baseline} for item, baseline in zip(latest, value, strict=True)]
                if value != latest:
                    raise ValueError(f"JAX scoring archives disagree on {key}")
        study = stored
    for r in study.get("rows", []):
        if r["scope"] != "benchmark300":
            continue
        if r["n"] != 300 or r["protocol"] not in ("single_start", "multistart"):
            raise ValueError("Unexpected Zirong-JAX fit or cohort")
        multi = r["protocol"] == "multistart"
        labels = ["Center", "Random 1", "Random 2"] if multi else [r["start"]]
        if [p["label"] for p in r["starting_errors"]] != labels:
            raise ValueError("Unexpected starting vectors in the branch JAX archive")
        protocol = ("290 cells · 4 substeps + 4 Rannacher half-steps · 3 × 300 iterations" if multi else
                    "580 cells · 16 substeps · 150 iterations")
        chart_start = "Best of 3 · 290 cells" if multi else f"{r['start']} · 580 cells"
        yield NumericalFit("290 × 151", r["domain"], "JAX L-BFGS-B", r["start"], r["currents"],
                           r["D_median_pct"], r["t_median_rmse"], r["t_median_relative_pct"],
                           r["median_evaluations"], r["seconds_mean"],
                           protocol, r["starting_errors"], start_grid="290 × 151" if r["start"] == "FNO" else "",
                           timed_stages="JIT + three fits" if multi else "JIT + fit", mean_calls=r["evals_mean"],
                           chart_start=chart_start, device="One CPU core" if multi else "10-core Mac CPU · one core per fit",
                           budget=("Three starts, up to 300 iterations each. ftol = 10⁻¹⁵, gtol = 10⁻¹¹. Retain the lowest misfit."
                                   if multi else "Up to 150 iterations or 220 value/gradient calls. ftol = 10⁻¹¹, gtol = 10⁻⁵, 20 line-search steps."),
                           shared_seconds=0. if multi else native_prior_seconds.get((r["domain"], r["currents"])), setup_seconds=0.,
                           timing_scope=("All three fits and JIT compilation as incurred." if multi else
                                         "Worker JIT warmup and optimization. FNO inference took place before this timer."))


def numerical_section(db, expected):
    branch = db.get("zirong_jax290")
    if branch is None:
        branch = json.loads((HERE / "zirong_jax_results/summary.json").read_text(encoding="utf-8"))
    material = {r["id"]: r for r in db["materials"]}
    truth = np.asarray([material[mid]["truth"] for mid in expected])
    fine_fits = list(derivative_free_fits(db["fine_df"], expected, truth))
    # The imported one-current FNO starting vectors match the native corrected-data checkpoint.
    native_prior_seconds = {(fit.domain, fit.currents): fit.shared_seconds for fit in fine_fits
                            if fit.start == "FNO" and fit.start_grid == "290 × 151"}
    fits = [*fine_fits, *coarse_fits(db, expected, truth),
            *archived_jax_fits(branch, native_prior_seconds), *local_jax_fits(db.get("jax290", {}), expected, truth)]
    groups = defaultdict(list)
    rows = []
    cost_rows = []
    for fit in fits:
        extra_starts = fit.grid == "290 × 151" and fit.start in ("FNO + TTT", "MLP", "MLP + TTT")
        key = (fit.grid, fit.domain, extra_starts)
        group = {"Bayesian optimization": "Bayesian opt.", "Complex-step L-BFGS-B": "L-BFGS-B · CS"}.get(fit.method, fit.method)
        groups[key].append((group, fit.chart_start or fit.start, fit.currents, fit.d, fit.t, fit.t_relative, fit.starting_errors))
        start = fit.start + (f" · {fit.start_grid}" if fit.start_grid else "")
        calls = f"Median {fit.median_calls:g}"
        if fit.mean_calls is not None:
            calls += f" · mean {fit.mean_calls:.1f}"
        cost_rows.append(dict(family="Numerical methods", method=fit.method, domain=DOMAINS[fit.domain],
                              grid=fit.grid, currents=fit.currents, condition=f"{start} · {fit.protocol.rsplit(' · ', 1)[0]}",
                              budget=fit.budget, device=fit.device, seconds=fit.seconds, sd=None,
                              d_error=fit.d, t_error=fit.t, t_relative=fit.t_relative,
                              shared_s=fit.shared_seconds, shared_sd=None, setup_s=fit.setup_seconds, setup_sd=None,
                              timed=fit.timing_scope, n=300, calls=calls))
        scored_starts = [(p["label"], [*curve_scores(p["d"], p["t"]), f"{p['t_relative']:.3f}"])
                         for p in fit.starting_errors]
        before = scored_starts[0][1] if len(scored_starts) == 1 else [
            " / ".join(f"{label} {values[i]}" for label, values in scored_starts) for i in range(3)]
        rows.append([fit.grid, DOMAINS[fit.domain], fit.method, start, str(fit.currents), *before, *curve_scores(fit.d, fit.t),
                     f"{fit.t_relative:.3f}", f"{fit.median_calls:g}", "—" if fit.mean_calls is None else f"{fit.mean_calls:.1f}",
                     f"{fit.seconds:.3f}", fit.timed_stages, fit.protocol])
        if db.get("jax290", {}).get("rows"):
            rows[-1].append("—" if fit.converged is None else f"{fit.converged} / 300")
    cards = []
    for grid, domain, extra in sorted(groups, key=lambda key: (key[0] != "290 × 151", key[2], key[1] == "clean")):
        records = groups[grid, domain, extra]
        title = f"{grid} · {DOMAINS[domain]}" + (" · other learned starts" if extra else "")
        if grid == "20 × 13":
            note = "CS denotes the complex-step gradient. These clean fits all use 40 simulation cells and the same 300 materials."
            aliases = ["solvers-coarse"]
        else:
            noisy = domain == "gaussian_noisy"
            initializer_grid = "290 × 151" if noisy else "20 × 13"
            note = f"Derivative-free learned starts use {initializer_grid} inputs. Every point uses the same 300 test materials."
            aliases = ["solvers290"] if not noisy and not extra else []
            if any(r[0] == "JAX L-BFGS-B" for r in records):
                note += " Archived JAX fits use one current. The FNO start uses 580 solver cells and 16 substeps. The best-of-three fit uses 290 cells and four substeps."
                note += " It reports all three initial errors and the error of the retained fit. The winning start per material is unavailable in the archive."
                aliases.append("zirong-jax")
            if any(r[0] == "Local JAX L-BFGS-B" for r in records) and not any("jax290" in c["legacy_ids"] for c in cards):
                aliases.append("jax290")
        card = solver_card(title, note, records)
        card["legacy_ids"] = aliases
        cards.append(card)
    notes = ["Each row reports the median property errors on 300 matched materials over their observed concentration ranges. Calls count objective evaluations, including the gradient where the method uses one.",
             "The 290 × 151 derivative-free fits use 580 solver cells. The 20 × 13 clean study uses 40 cells. Its Bayesian optimization pilot covered 30 materials.",
             "Pipeline times include learned initialization where applicable. The archived JAX times include in-fit compilation and optimization. Its single-start FNO inference takes place before timing. Multistart calls and times include all three starts."]
    links = []
    if branch:
        notes.append("The Zirong-JAX branch has single-current clean fits on 255 of the 300 materials. The linked branch summary gives their scores. Single-current corrected Gaussian fits are available from FNO and from the best of center plus two random starts.")
        archived_scores = branch["source_url"].replace("/tree/", "/blob/") + "/fno/results/accuracy_cost_jax_jobs.csv"
        links = [("Archived JAX scores, including the 255-material clean cohort", archived_scores),
                 ("Zirong-JAX source · " + branch["commit"][:7], branch["source_url"])]
    columns = ["Observation grid", "Observations", "Method", "Start", "Currents", "Initial D error (%)", "Initial t₊ RMSE",
               "Initial t₊ relative L₂ (%)", "Final D error (%)", "Final t₊ RMSE", "Final t₊ relative L₂ (%)",
               "Median calls", "Mean calls", "Mean time (s/material)", "Timed stages", "Solver protocol"]
    if db.get("jax290", {}).get("rows"):
        columns.append("Optimizer converged")
        notes.append("The local JAX fit uses 580 cells, 16 substeps and a 500-iteration limit. Its reported pipeline time includes FNO inference when used. The number of concurrent fits varied during the run, reaching 16 in the final batch.")
    return dict(id="numerical-methods", title="Numerical methods", columns=columns,
                intro="Compare differentiable L-BFGS-B and derivative-free Nelder–Mead, CMA-ES and Bayesian optimization on the same observation grid and test cohort. Each plot shows the available starts and current counts for its selected observations.",
                rows=sorted(rows, key=lambda row: (row[0] != "290 × 151", row[1] == "Clean", row[2], row[3], row[4])),
                cards=cards, notes=notes, links=links, cost_rows=cost_rows)


def sections(db, archived=None, relative_by_archive=None):
    expected = {m["id"]: m["chosen"] for m in db["materials"][:300]}
    if len(expected) != 300:
        raise ValueError("The held-out material list must contain 300 unique materials")
    return [pinn_section(db, expected, archived, relative_by_archive), numerical_section(db, expected)]
