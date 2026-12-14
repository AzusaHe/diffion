"""CPU-only, out-of-current forward check of the eight validation materials.

From the repository root run in the project's CPU NumPy + Numba environment
    python -B one_current/publication/pinn_improvement/replay.py
All estimates are taken from saved one-current fits. No fitting or selection.
"""
import csv
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

# Isolate Numba's disk cache. Some previous runs loaded physics_fv as a
# top-level module, which makes their compiled cache incompatible here.
_scratch = tempfile.TemporaryDirectory(prefix="pinn_replay_")
os.environ["NUMBA_CACHE_DIR"] = _scratch.name
import numba
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
PROJECT = REPO.parent
DATA = PROJECT / "latest_synthetic_ml/data"
INDEX = REPO / "one_current/clean_gaussian/corrected_noisy_results/material_index.npz"
sys.path.insert(0, str(REPO))
from one_current.clean_gaussian import fine_fv, physics_fv

ARMS = {
    "fno": ("baseline", "initial"),
    "baseline": ("baseline", "final"),
    "balance_only": ("balance_joint", "initial"),
    "balance_joint": ("balance_joint", "final"),
    "fno_diffusion": ("fno_diffusion", "final"),
    "balance_diffusion": ("balance_diffusion", "final"),
    "balance_scaled": ("balance_scaled", "final"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@numba.njit(error_model="numpy")
def check_bounds(theta, current, times, target):
    """Mirror fine_fv.objective for bounds diagnostics. Verify MSE separately."""
    c = np.ones(580)
    previous = sse = 0.
    low = high = 1.
    for t, time in enumerate(times):
        span = time - previous
        while span > 1e-11:
            dt = min(span, min(.008, .00025 + .18 * previous))
            a, b = physics_fv.face_terms(c, theta, current)
            mid = physics_fv.update(c, a, b, current, dt / 2., 1.)
            a, b = physics_fv.face_terms(mid, theta, current)
            c = physics_fv.update(c, a, b, current, dt, .5)
            low = min(low, mid.min(), c.min())
            high = max(high, mid.max(), c.max())
            previous += dt
            span -= dt
        for x in range(290):
            d = .5 * (c[2*x] + c[2*x+1]) - target[t, x]
            sse += d*d
    return low, high, sse / target.size


def estimates(ids, chosen):
    vectors, provenance = {}, {}
    for method, (folder, stage) in ARMS.items():
        path = ROOT / folder / "measurements.csv"
        meta = json.loads((path.parent / "protocol.json").read_text(encoding="utf-8"))
        assert meta["index_sha256"] == sha(INDEX)
        np.testing.assert_array_equal(meta["ids"], ids)
        np.testing.assert_array_equal(meta["current_indices"], chosen)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["currents"] == "1" and r["stage"] == stage]
        assert sorted(int(r["material_id"]) for r in rows) == sorted(ids)
        vectors[method] = {
            int(r["material_id"]): np.array([float(r[f"theta_{j}"]) for j in range(8)])
            for r in rows
        }
        provenance[method] = dict(file=str(path.relative_to(ROOT)), stage=stage, sha256=sha(path))
    return vectors, provenance


def observations(mid, chosen, iota, truth):
    assert len(set(chosen)) == 3
    paths = {}
    for domain in ("clean", "Corrected_noisy_data/290_151_noised"):
        path, = (DATA / domain).glob(f"*/samples/material_{mid:06d}.npz")
        paths[domain] = sha(path)
        with np.load(path) as z:
            assert int(z["material_sample_id"]) == mid
            np.testing.assert_array_equal(z["iota"][chosen], iota)
            np.testing.assert_array_equal(np.r_[z["D_coefficients_01"], z["t_plus_coefficients_01"]], truth)
            if domain == "clean":
                valid = z["valid_time_mask"][chosen].astype(bool)
                tau = z["tau"].astype(float)
                field = z["concentration_nd"][chosen]
                assert field.shape == (3, 151, 1160)
                np.testing.assert_array_equal(z["x_faces_nd"], np.linspace(0, 1, 1161))
                np.testing.assert_array_equal(np.isfinite(field).all(-1), valid)
                target = field.reshape(3,151,290,4).mean(axis=-1, dtype=float)
            else:
                np.testing.assert_array_equal(z["noise_seed"], [20261124, 290, mid])
                np.testing.assert_array_equal(z["valid_time_mask"][chosen], valid)
                np.testing.assert_array_equal(z["tau"], tau)
    assert np.all(valid[:,0]) and np.all(valid.sum(axis=1) > 1)
    assert tau[0] == 0 and np.all(np.diff(tau) > 0)
    return valid, tau, target, paths


def replay(mid, method, theta, chosen, io, valid, tau, target):
    assert theta.shape == (8,) and np.all((theta >= 0.) & (theta <= 1.))
    row = dict(material_id=int(mid), method=method, fitted_index=int(chosen[0]), fitted_iota=io[0])
    squared, count = 0., 0
    excursions = 0
    for slot in (1,2):
        mask = valid[slot]
        n = int(mask.sum())
        err = fine_fv.objective(theta, io[slot:slot+1], tau[None,:], mask[None,:], target[slot:slot+1])
        low, high, checked = check_bounds(theta, io[slot], tau[mask], target[slot,mask])
        assert np.isfinite([low, high, err, checked]).all(), (mid, method, slot)
        np.testing.assert_allclose(checked, err, rtol=1e-11, atol=1e-20)
        row.update({f"unused{slot}_{key}": x for key,x in dict(
            index=int(chosen[slot]), iota=io[slot], frames=n, rmse_mM=3000*np.sqrt(err),
            min_c_nd=low, max_c_nd=high).items()})
        excursions += int(low < 0. or high > 2.)
        squared += n * err
        count += n
    row.update(rmse_mM=3000*np.sqrt(squared/count), outside_range_currents=excursions)
    return row


def run():
    with np.load(INDEX) as index:
        val = np.flatnonzero(index["split"] == "val")[:8]
        ids, chosen, io, truth = [index[key][val] for key in ("ids","chosen","iota","theta")]
    np.testing.assert_array_equal(ids, [16,23,24,31,40,77,78,86])
    vectors, arms = estimates(ids, chosen)
    vectors["truth"] = dict(zip(ids, truth))
    rows, sources = [], {}
    for i, mid in enumerate(ids):
        v, tau, target, hashes = observations(mid, chosen[i], io[i], truth[i])
        sources[str(mid)] = hashes
        results = {arm: replay(mid,arm,est[mid],chosen[i],io[i],v,tau,target) for arm,est in vectors.items()}
        for result in results.values():
            for ref in ("baseline", "fno"):
                result[f"delta_vs_{ref}_mM"] = result["rmse_mM"] - results[ref]["rmse_mM"]
            rows.append(result)
    assert len(rows) == 8*len(vectors)
    summary = {}
    for method in vectors:
        group = [r for r in rows if r["method"] == method]
        assert len(group) == 8
        scores = np.array([r["rmse_mM"] for r in group])
        metrics = dict(median_mM=float(np.median(scores)), mean_mM=float(np.mean(scores)),
                       max_mM=float(np.max(scores)), outside_range_currents=sum(r["outside_range_currents"] for r in group))
        for ref in ("baseline", "fno"):
            delta = np.array([r[f"delta_vs_{ref}_mM"] for r in group])
            metrics[f"wins_vs_{ref}"] = int((delta<0).sum())
            metrics[f"median_paired_delta_vs_{ref}_mM"] = float(np.median(delta))
        summary[method] = metrics
    meta = dict(
        ids=ids.tolist(), current_indices=chosen.tolist(), validation_materials=8,
        fit="Corrected native 290 x 151 noisy data, first selected current only. Saved parameters only.",
        evaluation="Predict the other two selected currents independently at every original valid time including zero. No parameters are fitted. Truth uses the generating material coefficients.",
        target="Clean source, spatial mean of four 1160-grid cells per 290-bin observation. No averaging of noisy observations.",
        solver="Production CPU fine_fv.objective, float64, 580 uniform cells averaged in pairs, initial c=1, conservative linearly implicit midpoint corrector. Dimensionless dt=min(remaining interval,0.008,0.00025+0.18*t).",
        bounds="Min and max over all cells, including midpoint and end-step states. The solver clips c to [0,2] for property evaluation only. Excursions flagged and retained. Independent bounds replay checked against production MSE.",
        metric="3000 times root mean square dimensionless concentration residual over both unused currents, all 290 bins and all valid frames pooled per material, then median across eight materials. Wins count strict reductions in pooled RMSE.",
        trajectories_per_arm=16, missing_trajectories=0, summary=summary, arms=arms,
        numpy=np.__version__, numba=numba.__version__, index_sha256=sha(INDEX), sources_sha256=sources,
        sha256={p.name:sha(p) for p in [Path(__file__), Path(fine_fv.__file__), Path(physics_fv.__file__)]})
    with (ROOT / "replay.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "replay.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
