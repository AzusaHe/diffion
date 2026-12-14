"""Learned-model comparisons for the matched 300-material report."""
import base64
import gzip
import json
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np

if __package__:
    from .cohort300_metrics import relative_t_error
    from .native290_report import CROSS_KEYS, load_study, material_groups
    from .report import errors
    from .transport290_report import reference_stem
else:
    from cohort300_metrics import relative_t_error
    from native290_report import CROSS_KEYS, load_study, material_groups
    from report import errors
    from transport290_report import reference_stem


ROOT = Path(__file__).resolve().parent
DOMAINS = {"clean": "Clean", "gaussian_noisy": "Corrected Gaussian"}
MODELS = {"fno": "FNO", "conv_mlp": "CNN-MLP"}
PLOT_DOMAINS = {"clean": "clean", "gaussian_noisy": "noise"}


def repeat_estimate(values):
    values = list(values)
    if len(values) not in (1, 3) or not np.isfinite(values).all():
        raise ValueError("Expected one or three finite measurements")
    return mean(values), stdev(values) if len(values) == 3 else None


def repeat_stats(values, digits):
    value, spread = repeat_estimate(values)
    text = f"{value:.{digits}f}"
    return text if spread is None else f"{text} ± {spread:.{digits}f}"


def add_plot_scores(series, group, label, count, diffusivity, transference):
    item = series.setdefault(label, {"group": group, "label": label, "values": {}})
    if count in item["values"]:
        raise ValueError(f"Duplicate plot setting for {label} at {count} currents")
    item["values"][count] = {"d": repeat_estimate(diffusivity), "t": repeat_estimate(transference)}


def learned_cost(method, grid, domain, currents, condition, budget, device, timed,
                 seconds, training, diffusivity, transference, transference_relative, tuning=None):
    per_material, sd = repeat_estimate(seconds)
    shared_s, shared_sd = repeat_estimate(training)
    d_error, d_error_sd = repeat_estimate(diffusivity)
    t_error, t_error_sd = repeat_estimate(transference)
    t_relative, t_relative_sd = repeat_estimate(transference_relative)
    row = dict(family="Test-time training" if tuning is not None else "Inverse models",
               method=method, grid=grid, domain=DOMAINS[domain], currents=currents,
               condition=condition, budget=budget, device=device, timed=timed, n=300,
               seconds=per_material, sd=sd, shared_s=shared_s, shared_sd=shared_sd,
               d_error=d_error, t_error=t_error, d_error_sd=d_error_sd, t_error_sd=t_error_sd,
               t_relative=t_relative, t_relative_sd=t_relative_sd)
    if tuning is not None:
        row["setup_s"], row["setup_sd"] = repeat_estimate(tuning)
    return row


def training_budget(meta):
    # The original coarse experiment records only epochs in its result JSON.
    # Its trainer uses the same effective batch of 64 as the later archives.
    batch = meta.get("batch_size", 64)
    batches = (meta["n_train"] + batch - 1) // batch
    return (f'{meta["epochs"]} shared epochs of AdamW ({meta["epochs"] * batches:,} updates, '
            f'batch {batch}, {meta["n_train"]:,} training materials)')


def ttt_budget(parent, meta):
    return (f'{training_budget(parent)}. {meta["ttt_steps"]} AdamW updates per test material. '
            f'Three rates tested on 100 validation materials. Selected LR {meta["ttt_lr"]:g}.')


def forward_timer(n, batch, repeats):
    return (f"Forward inference on {n} held-out materials, batch {batch}. "
            f"Mean of {repeats} passes after warm-up. Feature preparation excluded.")


def transfer(db):
    # The signed archive loader pairs current selections and IDs and rechecks
    # the published 300-material medians against the individual predictions.
    study = load_study(ROOT, db, True)
    if study is None:
        raise ValueError("Missing signed cross-domain results in cross_domain_290_results")
    if "cross290" in db and study["summary_csv"].splitlines() != db["cross290"]["summary_csv"].splitlines():
        raise ValueError("The source report and transfer archives disagree")
    records = {(r["architecture"], r["train_domain"], r["test_domain"], r["currents"], r["seed"]): r
               for r in study["rows"] if r["n_test"] == 300}
    cases = material_groups(gzip.decompress(base64.b64decode(study["materials_gz"])), CROSS_KEYS)
    cohort = db["materials"][:300]
    truth = [m["truth"] for m in cohort]
    rows, series, costs = [], {}, []
    protocol = study["protocol"]
    for model, test, train, count in product(MODELS, DOMAINS, DOMAINS, (1, 3)):
        fits = [records[model, train, test, count, k] for k in range(3)]
        d = [r["D_median_pct"] for r in fits]
        t = [r["t_median_rmse"] for r in fits]
        relative = []
        for k in range(3):
            by_id = {int(row["material_id"]): row for row in cases[train, test, count, model, k]}
            matched = [by_id[m["id"]] for m in cohort]
            scores = relative_t_error([float(row["t_rmse"]) for row in matched], truth,
                                      [float(row["observed_c_min"]) for row in matched],
                                      [float(row["observed_c_max"]) for row in matched])
            relative.append(float(np.median(scores)))
        label = f"{MODELS[model]} · {PLOT_DOMAINS[train]} → {PLOT_DOMAINS[test]}"
        add_plot_scores(series, MODELS[model], label, count, d, t)
        rows.append([MODELS[model], DOMAINS[train], DOMAINS[test], str(count),
                     repeat_stats(d, 2), repeat_stats(t, 5), repeat_stats(relative, 2),
                     repeat_stats((r["train_s"] for r in fits), 1),
                     repeat_stats((1000*r["inference_s_per_material"] for r in fits), 3)])
        source = reference_stem(ROOT, train, count, model, 0).with_suffix(".json")
        meta = json.loads(source.read_text(encoding="utf-8"))
        costs.append(learned_cost(
            MODELS[model], "290 × 151", test, count, f"Trained on {DOMAINS[train]}. Standard inputs.",
            f"{training_budget(meta)}. Frozen inference.", protocol["device"],
            forward_timer(protocol["full_test"], protocol["test_batch"], protocol["repeats"]),
            (r["inference_s_per_material"] for r in fits), (r["train_s"] for r in fits), d, t, relative))
    return dict(id="transfer", title="Clean and noisy transfer",
                intro="Each 290 × 151 model used its original training-domain normalization and frozen weights. Compare the two training domains at a fixed test domain and current count.",
                columns=["Model", "Trained on", "Tested on", "Currents", "D error (%)", "t₊ RMSE", "t₊ relative L₂ (%)",
                         "Training (s)", "Inference (ms/material)"], rows=rows, plot_series=list(series.values()), cost_rows=costs,
                notes=["Each row combines three independent trainings. Batched inference times come from the original 389-material timing pass and exclude feature preparation."])


def archive_fit(stem, cohort, domain):
    ids, truth = cohort
    meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    if domain == "gaussian_noisy" and meta.get("dataset_revision") != "corrected_grid_native_v1":
        raise ValueError(f"Missing corrected-data provenance in {stem}")
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"][:300], ids)
        lo, hi = data["lo"][:300], data["hi"][:300]
        scores = errors(data["theta"][:300], truth, lo, hi)
        relative = relative_t_error(scores[1], truth, lo, hi)
        total = len(data["ids"])
    if meta["n_test"] != total:
        raise ValueError(f"Prediction count differs from timing denominator in {stem}")
    return dict(d=float(np.median(scores[0])), t=float(np.median(scores[1])), relative=float(np.median(relative)),
                train=meta["train_s"], ms=1000*meta["test_s"]/total, meta=meta)


def accuracy_cost(fits):
    return [repeat_stats((r[key] for r in fits), digits)
            for key, digits in (("d", 2), ("t", 5), ("relative", 2), ("train", 1), ("ms", 3))]


def native_changes(db, cohort):
    derivative_rows, adaptation_rows = [], []
    derivative_series, adaptation_series = {}, {}
    derivative_costs, adaptation_costs = [], []
    native = db["transport290"]["rows"]
    for model, domain, count in product(MODELS, DOMAINS, (1, 3)):
        plot_group = f"{MODELS[model]} · {PLOT_DOMAINS[domain]}"
        matching = [r for r in native if r["domain"] == domain and r["architecture"] == model and r["currents"] == count]
        derivatives = sorted((r for r in matching if r["experiment"] == "Derivative inputs"), key=lambda r:r["seed"])
        if [r["seed"] for r in derivatives] != [0, 1, 2]:
            raise ValueError("Incomplete derivative-input repeats")
        ordinary, augmented = [], []
        for row in derivatives:
            base = archive_fit(reference_stem(ROOT, domain, count, model, row["seed"]), cohort, domain)
            fitted = archive_fit(ROOT / row["result"], cohort, domain)
            group = row["subsets"]["300"]
            np.testing.assert_allclose([base["d"], base["t"], fitted["d"], fitted["t"]],
                                       [group["baseline_D"], group["baseline_t"], group["D"], group["t"]])
            base["ms"] = 1000*row["baseline_inference_s_matched"]
            ordinary.append(base)
            augmented.append(fitted)
        for label, plot_label, fits in (("Standard", "standard", ordinary),
                                        ("With derivatives", "+ derivatives", augmented)):
            derivative_rows.append([DOMAINS[domain], MODELS[model], str(count), label, *accuracy_cost(fits)])
            add_plot_scores(derivative_series, plot_group, f"{plot_group} · {plot_label}", count,
                            (r["d"] for r in fits), (r["t"] for r in fits))
        # The transfer section already lists the in-domain standard checkpoints.
        meta = augmented[0]["meta"]
        derivative_costs.append(learned_cost(
            f"{MODELS[model]} with derivative inputs", "290 × 151", domain, count,
            f"Trained on {DOMAINS[domain]}. Adds cₜ, cₓ, cₓₓ and vₓ per current.",
            f"{training_budget(meta)}. Frozen inference.", meta["device"],
            forward_timer(meta["n_test"], meta["test_batch"], meta["test_repeats"]),
            (r["meta"]["test_s"]/r["meta"]["n_test"] for r in augmented), (r["train"] for r in augmented),
            (r["d"] for r in augmented), (r["t"] for r in augmented), (r["relative"] for r in augmented)))
        for row in matching:
            if row["experiment"] != "TTT":
                continue
            after = archive_fit(ROOT / row["result"], cohort, domain)
            before = ordinary[row["seed"]]
            s = row["subsets"]["300"]
            np.testing.assert_allclose([before["d"], before["t"], after["d"], after["t"]],
                                       [s["baseline_D"], s["baseline_t"], s["D"], s["t"]])
            for label, fit in (("before TTT", before), ("after TTT", after)):
                add_plot_scores(adaptation_series, plot_group, f"{plot_group} · {label}", count,
                                [fit["d"]], [fit["t"]])
            adaptation_rows.append([DOMAINS[domain], MODELS[model], str(count),
                                    f'{before["d"]:.2f}', f'{after["d"]:.2f}',
                                    f'{before["t"]:.5f}', f'{before["relative"]:.2f}',
                                    f'{after["t"]:.5f}', f'{after["relative"]:.2f}',
                                    f'{s["residual_before"]:.4f}', f'{s["residual_after"]:.4f}',
                                    f'{after["ms"]/1000:.3f}'])
            meta = after["meta"]
            adaptation_costs.append(learned_cost(
                f"{MODELS[model]} + TTT", "290 × 151", domain, count,
                f"Trained on {DOMAINS[domain]}. Each material adapts its own copy on the conservation residual.",
                ttt_budget(before["meta"], meta), meta["device"],
                f'Adaptation on {meta["n_test"]} held-out materials, batch {meta["test_batch"]}. '
                f'Preparation and the initial prediction were timed separately '
                f'({1000*meta["test_preprocessing_s"]/meta["n_test"]:.2f} ms/material combined).',
                [meta["test_s"]/meta["n_test"]], [meta["train_s"]], [after["d"]], [after["t"]], [after["relative"]],
                [meta["tune_s"]]))
    return [dict(id="derivative-inputs", title="Derivative inputs",
                 intro="The augmented inverse model receives four extra features per current (cₜ, cₓ, cₓₓ and vₓ). Compare it with the standard model trained and tested on the same 290 × 151 observations.",
                 columns=["Observations", "Model", "Currents", "Inputs", "D error (%)", "t₊ RMSE", "t₊ relative L₂ (%)",
                          "Training (s)", "Inference (ms/material)"], rows=derivative_rows,
                 plot_series=list(derivative_series.values()), cost_rows=derivative_costs,
                 notes=["Each row combines three independent trainings. Both inference timings use the matched batched protocol on the full held-out set."]),
            dict(id="adaptation", title="Test-time training",
                 intro="Each comparison starts from one trained 290 × 151 model. A separate copy adapts to each test material with 150 updates on its conservation residual.",
                 columns=["Observations", "Model", "Currents", "D before (%)", "D after (%)",
                          "t₊ RMSE before", "t₊ relative L₂ before (%)", "t₊ RMSE after", "t₊ relative L₂ after (%)",
                          "Residual before", "Residual after", "TTT (s/material)"],
                 rows=adaptation_rows, plot_series=list(adaptation_series.values()), cost_rows=adaptation_costs,
                 notes=["Each entry uses one paired training run. Residuals and property errors are medians over the matched cohort. Adaptation time is the published mean per material from the full evaluation. Clean CNN-MLP adaptation has no published 290 × 151 result."])]


def earlier_models(db, cohort):
    rows, costs = [], []
    names = {"fno": "FNO", "mlp": "Dense MLP", "fno_ttt": "FNO + TTT", "mlp_ttt": "Dense MLP + TTT",
             "cnn": "Native CNN"}
    for domain, method, count in product(DOMAINS, names, (1, 3)):
        slug = f"{domain}__{count}__{method}"
        if slug not in db["runs"]:
            continue
        repeats = 1 if method == "cnn" else 3
        fits = []
        for k in range(repeats):
            if domain == "gaussian_noisy":
                folder = ROOT / "corrected_noisy_results/grid20" / f"seed{k}"
            else:
                folder = ROOT / "results" if k == 0 else ROOT / "results_seeds" / str(k)
            fits.append(archive_fit(folder / slug, cohort, domain))
        observation_rows = db["runs"][slug]["observations"][:300]
        np.testing.assert_array_equal([r[0] for r in observation_rows], cohort[0])
        np.testing.assert_allclose(np.median([r[1:3] for r in observation_rows],axis=0),[fits[0]["d"],fits[0]["t"]])
        rows.append([DOMAINS[domain], names[method], str(count), str(repeats), *accuracy_cost(fits)])
        meta = fits[0]["meta"]
        grid = "20 × 13"
        condition = f"Trained on {DOMAINS[domain]}. Standard inputs."
        budget = f"{training_budget(meta)}. Frozen inference."
        tuning = None
        if method.endswith("_ttt"):
            condition = f"Trained on {DOMAINS[domain]}. Independent adaptation on the conservation residual."
            budget = ttt_budget(meta, meta)
            timed = (f'Adaptation on {meta["n_test"]} held-out materials, batch {meta["test_batch"]}. '
                     'Features were prepared before timing. All three fits reused one validation rate search.')
            tuning = [meta["tune_s"]]
        elif method == "cnn":
            grid = "1,160 × 48"
            condition = f"Trained on {DOMAINS[domain]}. Native concentration with 48 change-aware keyframes."
            timed = (f'One pass on {meta["n_test"]} held-out materials, batch {meta["microbatch"]}. '
                     'Includes on-device channel assembly, forward inference and output transfer to CPU.')
        else:
            timed = forward_timer(meta["n_test"], meta["test_batch"], meta["test_repeats"])
        costs.append(learned_cost(names[method], grid, domain, count, condition, budget, meta["device"], timed,
                                  (r["meta"]["test_s"]/r["meta"]["n_test"] for r in fits),
                                  (r["train"] for r in fits), (r["d"] for r in fits),
                                  (r["t"] for r in fits), (r["relative"] for r in fits), tuning))
    return dict(id="earlier-models", title="Earlier inverse models",
                intro="The FNO and dense MLP used 20 × 13 observations. The native CNN used 1,160 spatial cells and 48 keyframes. The table includes methods with published scores on all 300 matched materials.",
                columns=["Observations", "Model", "Currents", "Trainings", "D error (%)", "t₊ RMSE", "t₊ relative L₂ (%)",
                         "Training (s)", "Evaluation (ms/material)"], rows=rows, cost_rows=costs,
                notes=["TTT uses the already trained parent network. Its training time is the shared parent cost and its evaluation time includes adaptation. The corrected noisy coarse TTT and native CNN experiments lack full-cohort retests."])


def sections(db):
    materials = db["materials"][:300]
    ids = [m["id"] for m in materials]
    truth = [m["truth"] for m in materials]
    if len(set(ids)) != 300:
        raise ValueError("Expected 300 distinct held-out materials")
    cohort = ids, truth
    return [transfer(db), *native_changes(db, cohort), earlier_models(db, cohort)]
