"""Evaluate the archived JAX L-BFGS-B concentration objective at known coefficients.

One simulated trajectory supplies both current counts and both data comparisons.
No fitting. Run with the benchmark cache/jax_env interpreter.
"""
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import numpy as np
import jax
import jax.numpy as jnp

PACKET = Path(__file__).resolve().parents[1]
REPO = PACKET.parents[1]
sys.path.insert(0, str(REPO))
from one_current.clean_gaussian import jax290 as run


@jax.jit
def forward(theta, current, times):
    protocol = run.Protocol(run.BernsteinMaterial(jnp.asarray(run.RHO_COEFF)),
                            jnp.ones(run.CELLS), times, current)
    cells, info = run.simulate(theta, protocol, run.uniform_grid(run.CELLS), run.OPTIONS)
    return cells.reshape(times.size, 290, 2).mean(-1), info["valid_obs"]


def main():
    state = run.Inputs()
    protocol = json.loads((run.OUT / "protocol.json").read_text())
    for key in ("implementation_sha256", "solver_cells", "steps_per_positive_time_interval", "x64", "material_index_sha256"):
        assert state.protocol[key] == protocol[key], key
    with (run.OUT / "materials.csv").open(encoding="utf-8", newline="") as handle:
        recorded = {(int(r["material_id"]), int(r["currents"])): r for r in csv.DictReader(handle)
                    if r["domain"] == "gaussian_noisy" and r["start"] == "fno"}

    def evaluate(row):
        mid = int(state.ids[row])
        y, mask, times, checksum = state.load(row, "gaussian_noisy")
        clean, cleanmask, clean_t, _ = state.load(row, "clean")
        np.testing.assert_array_equal(mask, cleanmask)
        np.testing.assert_array_equal(times, clean_t)
        SSE = np.zeros(3)
        count = 0
        y_sum = 0.
        result = []
        for j, valid in enumerate(mask):
            n = int(valid.sum())
            t = np.pad(times[1:n], (0, run.bucket(n-1)-(n-1)), mode="edge")
            trajectory, ok = forward(state.truth[row], state.iota[row, j], t)
            assert np.asarray(ok)[:n-1].all()
            pred = np.concatenate((np.ones((1,290)), np.asarray(trajectory)[:n-1]))
            noisy_c = y[j,:n]
            clean_c = clean[j,:n]
            SSE += [(v*v).sum() for v in (pred-noisy_c, pred-clean_c, noisy_c-clean_c)]
            count += noisy_c.size
            y_sum += noisy_c.sum()
            k = j+1
            if k in (1,3):
                ref = recorded[mid,k]
                assert checksum == ref["sample_sha256"]
                assert json.loads(ref["current_indices"]) == state.chosen[row,:k].tolist()
                assert json.loads(ref["valid_frames"]) == mask[:k].sum(axis=1).tolist()
                err, clean_error, noise = np.sqrt(SSE / count)
                result.append(dict(material_id=mid,currents=k,n_valid_observations=count,
                                   truth_noisy_c_RMSE_nd=err,truth_noisy_c_RMSE_M=3*err,
                                   truth_clean_c_RMSE_nd=clean_error,
                                   measured_noisy_minus_clean_RMS_nd=noise,
                                   truth_noisy_scaled_objective=(err / (1.e-4*y_sum/count))**2,
                                   fitted_from_fno_noisy_c_RMSE_nd=float(ref["c_rmse"])))
        return result

    sample = evaluate(0)
    validation = json.loads((run.OUT / "validation.json").read_text())
    assert sample[0]["material_id"] == validation["material_id"]
    np.testing.assert_allclose(sample[1]["truth_noisy_c_RMSE_nd"], validation["gaussian_noisy_truth_c_rmse_three"], rtol=1.e-8)
    np.testing.assert_allclose(sample[0]["truth_clean_c_RMSE_nd"], validation["clean_truth_c_rmse"], rtol=1.e-8)
    print("Verified archived truth values for material", sample[0]["material_id"], flush=True)
    all_rows = sample.copy()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, rows in enumerate(pool.map(evaluate, range(1,300)), start=2):
            all_rows.extend(rows)
            if i % 30 == 0:
                print(f"{i}/300",flush=True)
    target = PACKET / "tables/jax_true_theta_noisy_300.csv"
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sample[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    for k in (1,3):
        selected = [r for r in all_rows if r["currents"] == k]
        print(k, {key:np.median([r[key] for r in selected]) for key in list(sample[0])[3:]})


if __name__ == "__main__":
    main()
