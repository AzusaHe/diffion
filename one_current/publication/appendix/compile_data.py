"""Rescore archived one-current PINN predictions and assemble the Appendix J CSVs."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from check_tables import HERE, read, verify

STARTS = {
    "Center": "Center",
    "FNO": "FNO",
    "FNO + TTT": "FNO + TTT",
    "Derivative-input FNO": "FNO-D",
    "FNO + TTT (20 × 13 initializer)": "TTT (20 × 13)",
}
AUXILIARY = {
    "heldout": {
        "fno": ("FNO", "Initial prediction"),
        "weak": ("FNO", "Integral fit"),
        "baseline": ("FNO", "Standard PINN"),
        "balance_joint": ("Integral", "Standard PINN"),
        "fno_diffusion": ("FNO", "Profile PINN"),
        "balance_diffusion": ("Integral", "Profile PINN"),
    },
    "precision": {
        "no_prior": ("FNO", "Hybrid method"),
        "tanh": ("FNO", "Hybrid + penalty"),
        "linear": ("FNO", "Linear + penalty"),
    },
}


def single(path):
    return [r for r in read(path) if r["currents"] == "1"]


def save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_curves(lo, hi, truth, start, final):
    # The dimensionless concentration scale is 3 mol/L and u is in [0, 1].
    u = np.linspace(lo, hi, 301, axis=1) / 2
    basis = np.stack([(1-u)**3, 3*u*(1-u)**2, 3*u*u*(1-u), u**3], axis=2)

    def curves(theta):
        d = 0.1 * 20**np.einsum("ijk,ik->ij", basis, theta[:, :4])
        t = 1.25 * np.einsum("ijk,ik->ij", basis, theta[:, 4:]) - 0.25
        return d, t

    def norm(arr):
        return np.linalg.norm(arr, axis=1)

    dt, tt = curves(truth)

    def scores(theta):
        d, t = curves(theta)
        return 100*norm(d-dt)/norm(dt), norm(t-tt)/np.sqrt(301), 100*norm(t-tt)/norm(tt)

    return scores(start), scores(final)


def matched(benchmark, tables):
    names = {"center": "Center", "fno": "FNO", "fno_ttt": "FNO + TTT", "fno_derivatives": "FNO-D"}
    preparation = {
        (r["domain"], names[r["start"]]): float(r["initialization_s_per_material"])
        for r in single(benchmark / "transport290_accuracy_cost.csv")
        if r["experiment"] == "PINN" and r["method"] == "standard" and r["anchor"] == "0"
    }
    preparation["clean", "TTT (20 × 13)"] = next(
        float(r["archived_start_mean_s"])
        for r in single(benchmark / "fine_cv_300_all_weights_accuracy_cost.csv")
        if r["domain"] == "clean" and r["start"] == "fno_ttt"
    )
    with np.load(benchmark / "corrected_noisy_results/material_index.npz") as idx:
        take = np.flatnonzero(idx["split"] == "test")[:300]
        ids = idx["ids"][take]
        truth = idx["theta"][take].astype(float)
        selected = idx["chosen"][take, :1]

    summaries, materials = [], []
    for r in single(tables / "synthetic_accuracy_cost_300.csv"):
        if r["report_section"] != "pinn290":
            continue
        domain = r["test_domain"]
        start = STARTS[r["start"]]
        anchor = {"off": "Off", "own_start": "On"}[r["curve_anchor"]]
        finish = "Standard" if r["method"] == "Standard PINN" else r["method"].split(" · ")[-1]
        # Source paths originally included the checkout name.
        source = Path(r["source"])
        if source.parts[0] == "diffion-ms":
            source = Path(*source.parts[1:])
        path = benchmark / source.relative_to("one_current/clean_gaussian")
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))
        if domain != "clean" and metadata["dataset_revision"] != "corrected_grid_native_v1":
            raise ValueError(f"Unexpected noisy revision in {path}")
        with np.load(path) as result:
            np.testing.assert_array_equal(result["ids"], ids)
            np.testing.assert_array_equal(result["current_indices"], selected)
            np.testing.assert_array_equal(result["total_updates"], 500)
            lo, hi = result["lo"].clip(0, 2), result["hi"].clip(0, 2)
            initial, final = score_curves(lo, hi, truth, result["theta0"], result["theta"])
            elapsed = result["elapsed_s"]
        d0, t0, _ = initial
        d, t, rel = final
        initial_medians = list(map(np.median, initial))
        final_medians = list(map(np.median, final))
        cols = ("D_relative_L2_pct", "t_plus_RMSE", "t_plus_relative_L2_pct")
        np.testing.assert_allclose(final_medians, [float(r[k]) for k in cols], rtol=2e-6)
        if r["start_D_relative_L2_pct"]:
            np.testing.assert_allclose(initial_medians[:2], [float(r["start_"+k]) for k in cols[:2]],
                                       rtol=2e-6)
        summaries.append(dict(
            data=domain, grid="290x151", currents=1, n=300, start=start, anchor=anchor,
            finish=finish, ttt_steps=int(r["ttt_updates"]), adam_steps=500,
            D0_pct=initial_medians[0], t0_RMSE=initial_medians[1], t0_relative_pct=initial_medians[2],
            D_pct=final_medians[0], t_RMSE=final_medians[1], t_relative_pct=final_medians[2],
            both_below_start=int(np.sum((d < d0) & (t < t0))), median_fit_s=np.median(elapsed),
            mean_pipeline_s=r["time_s_per_material"], source=r["source"],
            mean_start_s=preparation[domain, start],
        ))
        for i, mid in enumerate(ids):
            materials.append(dict(
                data=domain, start=start, anchor=anchor, finish=finish, material_id=int(mid),
                selected_current_index=int(selected[i, 0]), observed_low_M=lo[i]*3, observed_high_M=hi[i]*3,
                D0_pct=d0[i], t0_RMSE=t0[i], D_pct=d[i], t_RMSE=t[i], t_relative_pct=rel[i],
                fit_s=elapsed[i],
            ))
    return summaries, materials


def expanded(root):
    summaries, materials = [], []
    for folder, models in AUXILIARY.items():
        hybrid = folder == "precision"
        source = folder + ("/summary.csv" if hybrid else "/aggregate.csv")
        rows = single(root / source)
        for method, (start, name) in models.items():
            for n in (300, 389):
                r, = [r for r in rows if r["method"] == method and int(r["n"]) == n]
                summaries.append(dict(
                    data="corrected Gaussian", n=n, currents=1, grid="290x151", start=start, method=name,
                    D_pct=float(r["median_D_rel_L2_pct"]), t_RMSE=float(r["median_t_RMSE"]),
                    t_relative_pct=float(r["median_t_rel_L2_pct"]),
                    median_s=float(r["median_fit_s" if hybrid else "median_total_s"]), source=source,
                ))
        for r in single(root / folder / "per_material.csv"):
            if r["method"] not in models:
                continue
            start, name = models[r["method"]]
            current, = json.loads(r["current_indices"])
            materials.append(dict(
                data="corrected Gaussian", start=start, method=name, material_id=r["material_id"],
                benchmark300=r["benchmark300"], selected_current_index=current,
                observed_low_M=3*max(0., float(r["lo"])), observed_high_M=3*min(2., float(r["hi"])),
                D_pct=r["D_rel_L2_pct"], t_RMSE=r["t_RMSE"], t_relative_pct=r["t_rel_L2_pct"],
                time_s=r["fit_s" if hybrid else "total_s"], source=folder+"/per_material.csv",
                source_method=r["method"],
            ))
    return sorted(summaries, key=lambda r: r["n"]), materials


def pilots(benchmark, tables):
    rows = []
    small = single(tables / "synthetic_PINN_20x13_pilot6.csv")
    order = [
        "Standard · c", "Standard · c and v", "Staged · c · w = 1", "Staged · c · w = 100",
        "Staged · c and v · w = 1", "Staged · c and v · w = 100", "Data-first · Joint finish",
        "Two-stage · Frozen fields", "Data-first · With correction", "Solver + corr. · wᴅ = 0.01",
        "Solver + corr. · wᴅ = 1",
    ]
    for r in sorted(small, key=lambda x: (order.index(x["method"]), x["start"],
                                           x["field_derivative_loss"], x["test_domain"])):
        rows.append(dict(
            data=r["test_domain"], currents=1, grid="20x13", start=r["start"], method=r["method"],
            slope_loss=r["field_derivative_loss"], n_scored=6, n_timed=r["n_materials_for_timing"],
            D_pct=r["D_relative_L2_pct"], t_RMSE=r["t_plus_RMSE"], mean_pipeline_s=r["time_s_per_material"],
            budget=r["budget"], source=r["source"],
        ))
    other = [r for r in single(benchmark / "all_accuracy_cost.csv") if r["family"] == "PINN refinement"]

    def add(method, start, name, arm=None):
        for domain in ("clean", "gaussian_noisy"):
            if method == "cnn_pinn" and domain != "clean":
                continue
            r, = [v for v in other if v["domain"] == domain and v["method"] == method
                  and (arm is None or v["arm"] == arm)]
            if domain != "clean" and r["dataset_revision"] != "corrected_grid_native_v1":
                raise ValueError(f"Unexpected noisy revision for {method}")
            rows.append(dict(
                data=domain, currents=1, grid=r["observation_grid"] or "native", start=start, method=name,
                slope_loss=arm or "—", n_scored=r["n_test"], n_timed=r["n_test"], D_pct=r["D_median_pct"],
                t_RMSE=r["t_median_rmse"], mean_pipeline_s=r["pipeline_s_per_material"], budget=r["budget"],
                source="all_accuracy_cost.csv/"+method,
            ))

    starts = {"center": "Center", "fno_ttt": "FNO + TTT"}
    widths = {"": "Base 400", "wide_": "Wide 400", "wide500_": "Wide 500"}
    methods = {"standard": "Standard", "correction_w1": "w = 1", "correction_w100": "w = 100"}
    for prefix, width in widths.items():
        for method, label in methods.items():
            for key, start in starts.items():
                add(f"grid290_cv_{prefix}{method}_{key}", start, f"{width} {label}")
    for key, start in starts.items():
        for arm in ("control", "slopes"):
            add("pinn_fine_"+key, start, "Fine-grid data first", arm)
    add("cnn_pinn", "CNN", "CNN-initialized PINN", "control")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publication", type=Path, default=HERE.parent,
                        help="Directory containing tables and pinn_improvement")
    parser.add_argument("--benchmark", type=Path, default=HERE.parents[1] / "clean_gaussian",
                        help="Directory containing the saved NPZ and JSON results")
    parser.add_argument("--write", action="store_true", help="Replace the five generated CSV files")
    args = parser.parse_args()
    tables = args.publication / "tables"
    core, raw = matched(args.benchmark, tables)
    extra, records = expanded(args.publication / "pinn_improvement")
    output = {
        "native_290_summary.csv": core,
        "native_290_by_material.csv": raw,
        "expanded_test_sets.csv": extra,
        "expanded_by_material.csv": records,
        "test_pilots.csv": pilots(args.benchmark, tables),
    }
    # Check the whole generated set before replacing any file.
    with TemporaryDirectory() as staging:
        folder = Path(staging)
        (folder / "method_budgets.csv").write_bytes((HERE / "method_budgets.csv").read_bytes())
        for name, rows in output.items():
            save(folder / name, rows)
        verify(folder)
        if args.write:
            for name in output:
                (HERE / name).write_bytes((folder / name).read_bytes())
            print("Wrote five Appendix J CSV files.")
        else:
            print("Rescored the archived runs in memory. Use --write to replace the CSVs.")


if __name__ == "__main__":
    main()
