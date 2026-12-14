"""Extract and independently verify the local FNO-start JAX scores used in the cost plot.

No solver calls. fit_s is CPU worker wall time including contention. total_s adds
amortized FNO inference. The archived concentration residual compares with noisy data.
"""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HELD = HERE.parent / "heldout"
BENCH = HERE.parents[2] / "clean_gaussian"
JAX = BENCH / "jax290_results"
INDEX = BENCH / "corrected_noisy_results/material_index.npz"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(y, truth, lo, hi):
    u = np.linspace(max(0., lo), min(2., hi), 301) / 2
    basis = np.stack(((1-u)**3, 3*u*(1-u)**2, 3*u*u*(1-u), u**3), axis=1)
    d, dtrue = (20.**(basis @ p[:4]) for p in (y, truth))
    t, ttrue = (1.25*(basis @ p[4:]) - .25 for p in (y, truth))
    rms = lambda x: np.sqrt(np.mean(x*x))
    return 100*rms(d-dtrue)/rms(dtrue), rms(t-ttrue), 100*rms(t-ttrue)/rms(ttrue), rms(y-truth)


def main():
    protocol = json.loads((JAX / "protocol.json").read_text())
    manifest = json.loads((JAX / "completion_manifest.json").read_text())
    assert manifest["complete"] and manifest["materials_sha256"] == sha(JAX / "materials.csv")
    assert protocol["domains"]["gaussian_noisy"] == "Corrected_noisy_data/290_151_noised"
    assert protocol["observation_grid"] == [290, 151] and protocol["material_index_sha256"] == sha(INDEX)
    with np.load(INDEX) as data:
        test = np.flatnonzero(data["split"] == "test")[:300]
        ids, choices, truth = (data[key][test] for key in ("ids", "chosen", "theta"))
    assert len(set(ids)) == 300
    paired = {(int(r["currents"]), int(r["material_id"])): r for r in rows(HELD / "per_material.csv")
              if r["benchmark300"] == "1" and r["method"] == "fno"}
    fitted = [r for r in rows(JAX / "materials.csv") if r["domain"] == "gaussian_noisy" and r["start"] == "fno"]
    lookup = {(int(r["currents"]), int(r["material_id"])): r for r in fitted}
    assert len(fitted) == len(lookup) == len(paired) == 600 and lookup.keys() == paired.keys()
    plot = {int(r["currents"]): r for r in rows(HELD / "plots/benchmark300_time_error.csv") if r["method"] == "jax"}
    result = []
    for k in (1, 3):
        init = protocol["initialization"][f"gaussian_noisy__{k}"]
        fno = BENCH / init["predictions_path"]
        assert init["predictions_sha256"] == sha(fno)
        meta = json.loads(fno.with_suffix(".json").read_text())
        fno_s = meta["test_s"] / meta["n_test"]
        assert fno_s == init["mean_FNO_inference_s"] and meta["dataset_revision"] == "corrected_grid_native_v1"
        with np.load(fno) as data:
            np.testing.assert_array_equal(data["ids"][:300], ids)
            starts = data["theta"][:300]
        group = []
        for i, mid in enumerate(ids):
            r, p = lookup[k, mid], paired[k, mid]
            assert r["protocol_sha256"] == manifest["protocol_sha256"] and r["sample_sha256"] == p["noisy_sha256"]
            assert json.loads(r["valid_frames"]) == json.loads(p["valid_frames"])
            assert json.loads(r["current_indices"]) == json.loads(p["current_indices"]) == choices[i, :k].tolist()
            lo, hi = float(r["observed_c_min"]), float(r["observed_c_max"])
            assert (lo, hi) == (float(p["lo"]), float(p["hi"]))
            np.testing.assert_array_equal(json.loads(r["theta0"]), starts[i])
            np.testing.assert_allclose([float(p[f"theta_{j}"]) for j in range(8)], starts[i], atol=1e-7, rtol=0)
            theta = np.array(json.loads(r["theta"]))
            assert theta.shape == (8,) and np.all((0 <= theta) & (theta <= 1))
            d, t, tr, th = scores(theta, truth[i], lo, hi)
            np.testing.assert_allclose([d, t], [float(r["D_pct"]), float(r["t_rmse"])], rtol=1e-9, atol=1e-12)
            fit = float(r["fit_s"])
            group.append(dict(material_id=int(mid), currents=k, method="jax", lo=lo, hi=hi,
                              D_rel_L2_pct=r["D_pct"], t_RMSE=r["t_rmse"], t_rel_L2_pct=tr, theta_RMSE=th,
                              c_rmse_noisy_mM=3000*float(r["c_rmse"]), fit_s=fit, fno_s=fno_s, total_s=fit+fno_s,
                              status=r["status"].strip(), evaluations=r["evaluations"], iterations=r["iterations"],
                              **{f"theta_{j}": v for j, v in enumerate(theta)}))
        values = lambda key: [float(q[key]) for q in group]
        stats = [np.median(values("D_rel_L2_pct")), np.median(values("t_RMSE")), np.mean(values("total_s"))]
        np.testing.assert_allclose(stats, [float(plot[k][key]) for key in ("D_pct", "t_RMSE", "mean_s")], rtol=1e-12)
        assert len(group) == int(plot[k]["n_error"])
        print(k, "currents, D%, t RMSE, s:", stats, Counter(q["status"] for q in group))
        result.extend(group)
    with (HERE / "jax_reference.csv").open("w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, fieldnames=list(result[0]))
        out.writeheader()
        out.writerows(result)


if __name__ == "__main__":
    main()
