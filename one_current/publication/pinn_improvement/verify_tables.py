"""Verify published scores from the compressed material index and prediction CSVs."""
import csv
import json
from pathlib import Path

import numpy as np

from precision.jax_reference import INDEX, scores

BASE = Path(__file__).resolve().parent
ERRORS = ("D_rel_L2_pct", "t_RMSE", "t_rel_L2_pct", "theta_RMSE")


def read_csv(path):
    with (BASE / path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify(source, ids, selected, truth):
    precision = source == "precision"
    order = "order_in_split" if precision else "test_order"
    time = "fit_s" if precision else "total_s"
    methods = (
        {"baseline", "fno", "balance_diffusion", "jax", "linear", "no_prior", "tanh", "weak_v2"}
        if precision else
        {"baseline", "fno", "balance_diffusion", "weak", "balance_joint", "fno_diffusion"}
    )
    groups = {}
    rows = read_csv(source + "/per_material.csv")
    for row in rows:
        k, i = int(row["currents"]), int(row[order]) - 1
        mid = int(row["material_id"])
        assert k in (1, 3) and 0 <= i < len(ids) and ids[i] == mid
        assert int(row["benchmark300"]) == int(i < 300)
        assert json.loads(row["current_indices"]) == selected[i, :k].tolist()
        arm = row["method"]
        assert arm in methods
        theta = np.array([float(row[f"theta_{j}"]) for j in range(8)])
        assert np.all((theta >= 0) & (theta <= 1))
        actual = scores(theta, truth[i], float(row["lo"]), float(row["hi"]))
        np.testing.assert_allclose(actual, [float(row[f]) for f in ERRORS], rtol=1e-7, atol=1e-8)
        by_id = groups.setdefault((arm, k), {})
        assert i not in by_id
        fields = ERRORS if precision and arm == 'fno' else (*ERRORS, time)
        by_id[i] = [float(row[f]) for f in fields]

    expected = set()
    for arm in methods:
        for k in (1, 3):
            assert set(groups[arm, k]) == set(range(300 if arm == "jax" else 389))
            expected.add((arm, k, 300))
            if arm != "jax":
                expected.add((arm, k, 389))
                if not precision:
                    expected.add((arm, k, 89))

    summary = read_csv(source + ("/summary.csv" if precision else "/aggregate.csv"))
    for row in summary:
        arm, k, n = row["method"], int(row["currents"]), int(row["n"])
        expected.remove((arm, k, n))
        indices = range(300, 389) if n == 89 else range(n)
        values = np.array([groups[arm, k][i] for i in indices])
        fields = ERRORS if precision and arm == 'fno' else (*ERRORS, time)
        reported = [float(row["median_" + f]) for f in fields]
        np.testing.assert_allclose(np.median(values, axis=0), reported, rtol=1e-9, atol=1e-11)
    assert not expected
    print(f"{source}: {len(rows)} individual estimates and {len(summary)} summary rows verified")


if __name__ == "__main__":
    with np.load(INDEX) as material_index:
        test = material_index["split"] == "test"
        ids, selected, truth = [material_index[k][test] for k in ("ids", "chosen", "theta")]
    assert len(set(ids)) == len(ids) == 389
    for study in ("heldout", "precision"):
        verify(study, ids, selected, truth)
