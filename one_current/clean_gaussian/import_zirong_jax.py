"""Rebuild zirong_jax_results/summary.json from a fetched Git commit, without running a solver."""
import csv
import io
import json
from pathlib import Path
import subprocess
import tarfile

import numpy as np

if __package__:
    from .cohort300_metrics import relative_t_error
    from .report import errors
else:
    from cohort300_metrics import relative_t_error
    from report import errors


HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
COMMIT = "58673c07d603b1d4265c7ddd998f875964513e69"
SOURCE = f"https://github.com/AzusaHe/diffion/tree/{COMMIT}"
SINGLE = "fno/results"
MULTI = ("one_current/clean_gaussian/"
         "diffsolver_jax_lbfgsb__noisy389__290x151_1current__init_center_2random")
SCORE_KEYS = ("D_median_pct", "D_mean_pct", "t_median_rmse", "t_mean_rmse")


def archive_files():
    data = subprocess.check_output(
        ["git", "-c", "safe.directory=" + REPO.as_posix(), "archive", COMMIT, SINGLE, MULTI],
        cwd=REPO)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        return {item.name: archive.extractfile(item).read() for item in archive if item.isfile()}


def aligned(source_ids, ids):
    source_ids = list(map(int, source_ids))
    if len(source_ids) != len(set(source_ids)) or len(set(map(int, ids))) != len(ids):
        raise ValueError("Repeated material ID")
    index = {material_id: i for i, material_id in enumerate(source_ids)}
    return [index[int(material_id)] for material_id in ids]


def read_npz(data):
    with np.load(data, allow_pickle=False) as npz:
        return dict(npz)


def read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def score_row(protocol, domain, start, scope, window, d, t, t_relative, seconds, calls, lo, hi):
    arrays = list(map(np.asarray, (d, t, t_relative, seconds, calls, lo, hi)))
    if any(a.shape != (len(d),) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Incomplete per-material scores")
    d, t, t_relative, seconds, calls, lo, hi = arrays
    return dict(protocol=protocol, domain=domain, currents=1, start=start, n=len(d),
                scope=scope, window=window, D_median_pct=float(np.median(d)), D_mean_pct=float(d.mean()),
                t_median_rmse=float(np.median(t)), t_mean_rmse=float(t.mean()),
                t_median_relative_pct=float(np.median(t_relative)), seconds_mean=float(seconds.mean()),
                median_evaluations=float(np.median(calls)), evals_mean=float(calls.mean()),
                median_observed_c_span=float(np.median(np.minimum(hi, 2) - np.maximum(lo, 0))),
                evals_note=("L-BFGS-B objective and gradient calls" if protocol == "single_start"
                            else "Total objective and gradient calls across all three starts"))


def verify_reference(row, expected, n_key, time_key):
    if int(expected[n_key]) != row["n"]:
        raise ValueError("Published material count disagrees with stored predictions")
    np.testing.assert_allclose([row[k] for k in SCORE_KEYS], [float(expected[k]) for k in SCORE_KEYS],
                               rtol=2e-5, atol=6e-9)
    np.testing.assert_allclose(row["seconds_mean"], float(expected[time_key]), rtol=1e-11)


def score_start(label, theta, truth, lo, hi):
    d, t = errors(np.broadcast_to(theta, truth.shape), truth, lo, hi)
    return dict(label=label, d=float(np.median(d)), t=float(np.median(t)),
                t_relative=float(np.median(relative_t_error(t, truth, lo, hi))))


def single_start_rows(files, split, index, controls):
    published = {(r["domain"], r["method"]): r
                 for r in read_csv(files[f"{SINGLE}/accuracy_cost_jax_jobs.csv"])}
    starts = {}
    rows = []
    for domain, initial in (("clean", "center"), ("clean", "fno"), ("gaussian_noisy", "fno")):
        fno = read_npz(io.BytesIO(files[f"{SINGLE}/{domain}__1__fno.npz"]))
        local = controls[domain]
        loc = aligned(local["ids"], fno["ids"])
        for key in ("lo", "hi"):
            np.testing.assert_array_equal(fno[key], local[key][loc])
        np.testing.assert_allclose(fno["theta"], local["theta"][loc], atol=5e-5, rtol=0)
        starts[domain] = fno

        method = "lbfgs_jax_" + initial
        stem = f"{SINGLE}/{domain}__1__{method}"
        fit = read_npz(io.BytesIO(files[stem + ".npz"]))
        ids = fit["ids"]
        np.testing.assert_array_equal(ids, split[:300][np.isin(split[:300], fno["ids"])])
        fitted_rows = aligned(fno["ids"], ids)
        for key in ("lo", "hi"):
            np.testing.assert_array_equal(fit[key], fno[key][fitted_rows])
        packets = [json.loads(files[f"{stem}_fits/{original:03d}.json"]) for original in fitted_rows]
        np.testing.assert_array_equal([p["id"] for p in packets], ids)
        np.testing.assert_array_equal([p["theta"] for p in packets], fit["theta"])
        np.testing.assert_array_equal([p["evals"] for p in packets], fit["evals"])
        np.testing.assert_array_equal([p["elapsed_s"] + p["compile_s"] for p in packets], fit["elapsed_s"])
        np.testing.assert_array_equal([p["status"] for p in packets], fit["status"])
        if any(not (msg.startswith("CONVERGENCE") or msg == "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT")
               for msg in fit["status"]):
            raise ValueError("Unexpected solver termination")
        truth = index["theta"][aligned(index["ids"], ids)]
        d, t = errors(fit["theta"], truth, fit["lo"], fit["hi"])
        row = score_row("single_start", domain, "Center" if initial == "center" else "FNO",
                        "benchmark300" if len(ids) == 300 else "benchmark_subset",
                        "Own clean observed range" if domain == "clean" else "Own noisy observed range",
                        d, t, relative_t_error(t, truth, fit["lo"], fit["hi"]),
                        fit["elapsed_s"], fit["evals"], fit["lo"], fit["hi"])
        # fno/jax_worker.py casts to float64 and clips before the first L-BFGS-B call.
        theta0 = np.full(8, 0.5) if initial == "center" else np.clip(
            fno["theta"][fitted_rows].astype(float), 1e-6, 1 - 1e-6)
        row["starting_errors"] = [score_start(row["start"], theta0, truth, fit["lo"], fit["hi"])]
        row["iteration_cap_count"] = sum(p["status"].startswith("STOP") for p in packets)
        row["compile_s_mean"] = float(np.mean([p["compile_s"] for p in packets]))
        verify_reference(row, published[(domain, method)], "n_test", "s_per_material")
        rows.append(row)
    return rows, starts


def multistart_rows(files, split, index, starts):
    materials = read_csv(files[f"{MULTI}/diffsolver_per_material.csv"])
    published = {r["test"]: r for r in read_csv(files[f"{MULTI}/diffsolver_scores_290x151_1current.csv"])}
    ids = np.array([int(r["id"]) for r in materials])
    np.testing.assert_array_equal(ids, split)
    loc = aligned(index["ids"], ids)
    theta = np.array([[float(r[f"theta_fit_{j}"]) for j in range(8)] for r in materials])
    truth = np.array([[float(r[f"theta_true_{j}"]) for j in range(8)] for r in materials])
    np.testing.assert_array_equal(truth, index["theta"][loc])
    np.testing.assert_array_equal([float(r["iota"]) for r in materials], index["iota"][loc, 0])
    seconds, calls, recorded_d, recorded_t = [
        np.array([float(r[key]) for r in materials]) for key in ("wall_s", "nfev", "D_err_pct", "t_rmse")]
    noisy = starts["gaussian_noisy"]
    np.testing.assert_array_equal(noisy["ids"], ids)
    d, t = errors(theta, truth, noisy["lo"], noisy["hi"])
    relative = relative_t_error(t, truth, noisy["lo"], noisy["hi"])
    np.testing.assert_allclose(recorded_d, d, rtol=0, atol=5e-7)
    np.testing.assert_allclose(recorded_t, t, rtol=0, atol=5e-9)
    rows = []
    # fit_test290.py uses these same three vectors for every material, in this order.
    rng = np.random.default_rng(0)
    initial = [("Center", np.full(8, 0.5)), ("Random 1", rng.uniform(0.2, 0.8, 8)),
               ("Random 2", rng.uniform(0.2, 0.8, 8))]
    for scope, n in (("benchmark300", 300), ("archive389", len(ids))):
        row = score_row("multistart", "gaussian_noisy", "Center + two random starts", scope,
                        "Own noisy observed range", recorded_d[:n], recorded_t[:n], relative[:n], seconds[:n],
                        calls[:n], noisy["lo"][:n], noisy["hi"][:n])
        row["starting_errors"] = [score_start(label, theta0, truth[:n], noisy["lo"][:n], noisy["hi"][:n])
                                  for label, theta0 in initial]
        rows.append(row)
    verify_reference(rows[-1], published["gaussian_noisy_all389"], "n", "wall_s_per_material")

    clean = starts["clean"]
    ix = aligned(ids, clean["ids"])
    d, t = errors(theta[ix], truth[ix], clean["lo"], clean["hi"])
    row = score_row("multistart", "gaussian_noisy", "Center + two random starts", "archive344",
                    "Clean observed range", d, t, relative_t_error(t, truth[ix], clean["lo"], clean["hi"]),
                    seconds[ix], calls[ix], clean["lo"], clean["hi"])
    row["starting_errors"] = [score_start(label, theta0, truth[ix], clean["lo"], clean["hi"])
                              for label, theta0 in initial]
    verify_reference(row, published["gaussian_noisy"], "n", "wall_s_per_material")
    # This secondary window has a published summary. Preserve its precision for the four reported metrics.
    row.update({key: float(published["gaussian_noisy"][key]) for key in SCORE_KEYS})
    rows.append(row)
    return rows


def build():
    files = archive_files()
    split = np.array(json.loads((HERE / "trained_models/split_indices.json").read_text())["test"]["material_ids"])
    cohort = read_npz(HERE / "fine_df_results/cohort.npz")
    np.testing.assert_array_equal(cohort["ids"], split[:300])
    index = read_npz(HERE / "corrected_noisy_results/material_index.npz")
    loc = aligned(index["ids"], split[:300])
    np.testing.assert_array_equal(cohort["theta_true"], index["theta"][loc])
    np.testing.assert_array_equal(cohort["current_indices"], index["chosen"][loc])
    controls = {
        "clean": read_npz(HERE / "grid290_results/seed0/clean__1__fno.npz"),
        "gaussian_noisy": read_npz(HERE / "corrected_noisy_results/grid290/seed0/gaussian_noisy__1__fno.npz"),
    }
    rows, starts = single_start_rows(files, split, index, controls)
    rows.extend(multistart_rows(files, split, index, starts))
    return dict(
        branch="Zirong-JAX", commit=COMMIT, source_url=SOURCE, rows=rows,
        protocols=[
            dict(id="single_start", title="Single-start L-BFGS-B",
                 settings="580 finite-volume cells, 16 Crank–Nicolson substeps per frame and one start. L-BFGS-B allows 150 iterations and 220 function evaluations.",
                 timing_note="Mean CPU seconds per material include JIT warmup and fitting. The worker timer starts after the initial coefficients are available.",
                 noise_note="The noisy fit uses the supplied corrected 290 × 151 observations. Its FNO predictions and observed bounds match the local corrected-data checkpoint and test archive to numerical precision.",
                 source_url=SOURCE + "/fno"),
            dict(id="multistart", title="Three-start L-BFGS-B",
                 settings="290 finite-volume cells, four Crank–Nicolson substeps per frame and four Rannacher half steps. The optimizer tries the center and two fixed random starts with up to 300 iterations per start and keeps the lowest concentration misfit.",
                 timing_note="Mean CPU seconds per material include all three fits and JIT compilation as incurred. Evaluation counts also cover all three fits.",
                 noise_note="The branch assembled its noisy observations from the corrected 290_151_noised folder. All 389 selected currents and ground-truth coefficients agree with the local benchmark, and rescoring on the corrected observed bounds reproduces every published material score.",
                 source_url=SOURCE + "/" + MULTI)],
        notes=["Each fit uses one selected current and 290 × 151 observations. No three-current fit is present in either branch archive.",
               "The branch had clean observations for 255 of the first 300 test materials. Both clean single-start fits use those same 255 IDs.",
               "The 300-material multistart row is recomputed from the 389 noisy fits. The 344-material statistic scores a subset of those same noisy fits over each material’s clean observed range."])


if __name__ == "__main__":
    summary = build()
    folder = HERE / "zirong_jax_results"
    folder.mkdir(exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
