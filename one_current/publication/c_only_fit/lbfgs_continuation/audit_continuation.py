"""Independently replay the field checkpoints on raw files using CPU double precision."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paired_first_current import INDEX, quadrature_predictions, trajectories


def calculate(prediction, reference):
    square = (prediction - reference) ** 2
    wall = np.concatenate([square[:, :29], square[:, -29:]], axis=1)
    inside = square[:, 29:-29]
    mse, wall_mse, inner_mse = (x.mean() for x in (square, wall, inside))
    np.testing.assert_allclose(mse, 0.2 * wall_mse + 0.8 * inner_mse, rtol=1e-12)
    return {
        "rmse_mM": 3000 * np.sqrt(mse),
        "wall_rmse_mM": 3000 * np.sqrt(wall_mse),
        "interior_rmse_mM": 3000 * np.sqrt(inner_mse),
        "wall_sse_fraction": wall.sum() / square.sum(),
        "left_wall_rmse_mM": 3000 * np.sqrt(square[:, :29].mean()),
        "right_wall_rmse_mM": 3000 * np.sqrt(square[:, -29:].mean()),
    }


def audit(include_finals):
    torch.set_num_threads(2)
    with np.load(INDEX) as cohort:
        selected = np.flatnonzero(cohort["split"] == "val")[:8]
        ids, chosen = cohort["ids"][selected], cohort["chosen"][selected]
    assert ids.tolist() == [16, 23, 24, 31, 40, 77, 78, 86]

    with (HERE.parent / "lbfgs_measurements.csv").open(newline="") as src:
        prior = {(int(r["material_id"]), int(r["currents"])): r for r in csv.DictReader(src)}
    if include_finals:
        with (HERE / "measurements.csv").open(newline="") as src:
            continued = list(csv.DictReader(src))
    rows = []
    differences = []
    for mid, js in zip(ids, chosen):
        clean, noisy, mask, times, currents = trajectories(mid, js)
        for k in (1, 3):
            name = f"material_{mid:06d}_{k}current"
            source = prior[mid, k]
            assert int(source["lbfgs_iterations"]) == 100
            parent = HERE.parent / "cases" / (name + "_lbfgs.pt")
            stages = [("start", 100, parent, source)]
            if include_finals:
                group = [r for r in continued if int(r["material_id"]) == mid and int(r["currents"]) == k]
                group.sort(key=lambda r: int(r["additional_iterations"]))
                assert int(group[0]["additional_iterations"]) == 0
                for target in ("noisy", "clean"):
                    for metric in ("rmse_mM", "wall_rmse_mM", "interior_rmse_mM"):
                        key = f"{target}_{metric}"
                        np.testing.assert_allclose(float(group[0][key]), float(source[key]), atol=1e-4, rtol=1e-5)
                last = group[-1]
                assert last["status"] in ("iteration budget", "no parameter change")
                assert np.all(np.diff([int(r["additional_iterations"]) for r in group]) > 0)
                losses = np.array([float(r["objective"]) for r in group])
                assert np.all(losses[1:] <= losses[:-1] * (1 + 1e-5))
                assert all(int(r["total_iterations"]) == int(r["additional_iterations"]) + 100 for r in group)
                stages.append(("end", 100 + int(last["additional_iterations"]), HERE / "cases" / (name + ".pt"), last))
            for stage, updates, path, observed in stages:
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
                if stage == "end":
                    assert ckpt["settings"]["parent_sha256"] == hashlib.sha256(parent.read_bytes()).hexdigest()
                    assert ckpt["rows"][-1]["status"] == observed["status"]
                    assert ckpt["optimizer_state"]["state"][0]["func_evals"] == int(observed["closure_evaluations"])
                params = ckpt["weights"]
                assert [tuple(w.shape) for w, _ in params] == [(3,44), (44,47), (47,46), (46,1)]
                pred = quadrature_predictions(params, mask, times, currents, k)
                assert np.isfinite(pred).all()
                row = dict(material_id=int(mid), currents=k, stage=stage, cumulative_iterations=updates,
                           valid_bins=pred.size)
                for label, reference in (("clean", clean), ("noisy", noisy)):
                    values = calculate(pred, reference[:k][mask[:k]])
                    for suffix, value in values.items():
                        key = f"{label}_{suffix}"
                        row[key] = value
                        if key in observed:
                            error = abs(value - float(observed[key]))
                            limit = 0.002 if key.endswith("_mM") else 1e-4
                            assert error < limit, (mid, k, key, error)
                            if key.endswith("_mM"):
                                differences.append(error)
                rows.append(row)
    assert len(rows) == (32 if include_finals else 16)
    print("Independent scores per condition (all, wall, interior mM, wall SSE fraction, left/right wall mM)")
    for k in (1, 3):
        for stage in (["start", "end"] if include_finals else ["start"]):
            group = [r for r in rows if r["currents"] == k and r["stage"] == stage]
            vals = [[r["clean_" + suffix] for suffix in ("rmse_mM", "wall_rmse_mM", "interior_rmse_mM",
                                                        "wall_sse_fraction", "left_wall_rmse_mM",
                                                        "right_wall_rmse_mM")] for r in group]
            print(k, stage, np.median(vals,axis=0))
    print("Raw CPU vs recorded GPU metrics", len(differences), "max difference in mM", max(differences))
    if include_finals:
        with (HERE / "endpoint_replay.csv").open("w", newline="") as out:
            csvout = csv.DictWriter(out, fieldnames=list(rows[0]))
            csvout.writeheader()
            csvout.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-only", action="store_true")
    audit(not parser.parse_args().start_only)
