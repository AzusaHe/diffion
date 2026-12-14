"""Refit corrected-noisy material 2 starting exactly at its generating coefficients."""
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

PACKET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKET.parents[1]))
from one_current.clean_gaussian import jax290 as bench


def main():
    domain = "gaussian_noisy"
    mid = 2
    state = bench.Inputs()
    row, = np.flatnonzero(state.ids == mid)
    protocol = json.loads((bench.OUT / "protocol.json").read_text())
    for key in ("implementation_sha256", "solver_cells", "steps_per_positive_time_interval",
                "x64", "material_index_sha256", "maxiter", "maxfun", "ftol", "gtol"):
        assert state.protocol[key] == protocol[key], key
    mask = state.load(row, domain)[1]
    bench.compile_shapes({bench.bucket(int(k) - 1) for k in mask.sum(axis=1)})
    state.signature = bench.digest((state.signature + ":truth_start_material_2").encode())
    records = []
    with TemporaryDirectory() as temporary:
        bench.CHECKPOINTS = Path(temporary)
        for count in (1, 3):
            # The benchmark reads every explicit non-center start from this in-memory array.
            coefficients, lo, hi = state.starts[domain, count]
            coefficients = coefficients.copy()
            coefficients[row] = state.truth[row]
            state.starts[domain, count] = coefficients, lo, hi
            raw = bench.fit(state, row, domain, count, start="truth")
            assert raw["initial_D_pct"] == raw["initial_t_rmse"] == 0.0
            np.testing.assert_array_equal(raw["theta0"], state.truth[row])
            record = {k: raw[k] for k in ("domain", "material_id", "currents", "start", "initial_c_rmse",
                      "c_rmse", "initial_D_pct", "D_pct", "initial_t_rmse", "t_rmse", "iterations",
                      "evaluations", "status", "invalid_evaluations", "fit_s", "sample_sha256")}
            record["initial_c_rmse_mol_L"] = 3.0 * record["initial_c_rmse"]
            record["c_rmse_mol_L"] = 3.0 * record["c_rmse"]
            records.append(record)
            print(json.dumps(record), flush=True)
    destination = PACKET / "tables/jax_truth_start_material_2.csv"
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
