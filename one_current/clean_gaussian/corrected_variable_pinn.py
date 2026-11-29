"""Rerun the original variable-budget PINN controls and observed-slope fits on supplied noisy grids."""
import argparse
import json
import os
import shutil

import numpy as np
import torch

from derivative_benchmark import CORRECTIONS, METHODS
from pinn_benchmark import HERE, fit


DOMAIN = "gaussian_noisy"
OUTPUT = HERE / "corrected_binned_pinn_results"
CONCENTRATION_ONLY = ("standard_c", "staged_c_w1", "staged_c_w100")


def publish_pilot(count, method, start):
    # A value-only c/v control uses the original pilot optimizer and objective.
    # Its observed-slope metrics are computed after training.
    stem = f"{DOMAIN}__{count}__pinn_{method}_{start}"
    source = OUTPUT / "derivative_controls" / stem
    dest = OUTPUT / "results" / stem
    dest.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads(source.with_suffix(".json").read_text())
    assert record["spatial_derivative_weight"] == 0
    record["shared_control"] = source.relative_to(HERE).as_posix()
    tmp = dest.with_suffix(".tmp.npz")
    shutil.copyfile(source.with_suffix(".npz"), tmp)
    tmp.replace(dest.with_suffix(".npz"))
    tmp = dest.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(dest.with_suffix(".json"))


def fixed_fields(count):
    """Evaluate the actual 20 × 13 corrected data-first field checkpoint on fresh Sobol points."""
    from corrected_pinn_inputs import load_corrected
    from derivative_physics import check_fields
    from pinn_benchmark import CACHE, engine
    ids, _, ions, times, y, provenance = load_corrected(count)
    subset = np.arange(len(ids))
    with np.load(HERE / "corrected_noisy_results/material_index.npz") as z:
        index = {int(mid): i for i, mid in enumerate(z["ids"])}
        truth = z["theta"][[index[int(mid)] for mid in ids]]
    grid = engine.ObsGrid(np.arange(13), 20, 2)
    points = 2048
    losses = engine.Losses("cv", torch.float32, "cpu", n_res=points, n_times=6, n_cells=12, obs=grid)
    data = dict(ids=ids, iota=ions, tau=times, theta=truth, gaussian_noisy=y)
    cache = CACHE / "corrected_binned_pinn" / "variable"
    rows = [r for weight in (0,1)
            for r in check_fields(DOMAIN, count, weight, data, subset, losses, points, cache, OUTPUT)]
    dest = OUTPUT / "derivative_results" / f"fixed_field_physics_{count}.json"
    tmp = dest.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(dict(**provenance, method="pinn_data_first_fno_ttt",
        interior_points_per_current=points, boundary_times_per_current=min(points,256),
        metric="pde + vol + bc", rows=rows), indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--currents", nargs="+", type=int, choices=(1,3), default=[1,3])
    parser.add_argument("--starts", nargs="+", choices=("center","fno_ttt"), default=["center","fno_ttt"])
    parser.add_argument("--methods", nargs="+", choices=CONCENTRATION_ONLY + METHODS,
                        default=CONCENTRATION_ONLY + METHODS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fixed-fields", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    os.environ.setdefault("DIFFION_PINN_GRAPHS", "1")
    for count in args.currents:
        if args.fixed_fields:
            fixed_fields(count)
            continue
        for start in args.starts:
            for method in args.methods:
                if method in CORRECTIONS and start=="center":
                    continue
                arms = (None,) if method in CONCENTRATION_ONLY else (0.,1.)
                for weight in arms:
                    if not fit(DOMAIN, count, method, start, args.device, derivative_weight=weight, corrected=True):
                        raise FileNotFoundError(f"Missing corrected prerequisite for {count} / {method} / {start}")
                    if weight==0 and method!="frozen":
                        publish_pilot(count, method, start)


if __name__ == "__main__":
    main()
