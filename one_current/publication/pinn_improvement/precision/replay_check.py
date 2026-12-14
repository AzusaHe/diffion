"""Replay the first 300 matched 1- and 3-current estimates on their input currents.

CPU fine_fv midpoint solver shared by all arms, independent of the JAX and
learned forward calculations. No fitting. Errors pool 290 cells and all valid
frames including t=0 before taking each material's RMSE. The clean target
averages four 1160-grid cells. Corrected 290-grid measurements remain native.

Run with the benchmark's NumPy/Numba environment and python -B. Use
--controls-only before test_tanh finishes. The default reruns all three arms.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
HELD = HERE.parent / "heldout"
sys.path.insert(0, str(HERE.parent))
import replay as pilot
import numpy as np


def read(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def coeff(row):
    theta = np.array([float(row[f"theta_{j}"]) for j in range(8)])
    assert np.all((theta >= 0) & (theta <= 1))
    return theta


def simulate(mid, k, arm, theta, currents, valid, tau, target):
    sse, nframes, outside = 0., 0, 0
    low, high = 1., 1.
    for j in range(k):
        mask = valid[j]
        mse = pilot.fine_fv.objective(theta, currents[j:j+1], tau[None, :],
                                      mask[None, :], target[j:j+1])
        a, b, check = pilot.check_bounds(theta, currents[j], tau[mask], target[j, mask])
        assert np.all(np.isfinite([mse, check, a, b])), (mid, k, arm)
        np.testing.assert_allclose(check, mse, rtol=1e-11, atol=1e-20)
        sse += mse * mask.sum()
        nframes += mask.sum()
        low, high = min(low, a), max(high, b)
        outside += int(a < 0 or b > 2)
    return dict(material_id=mid, currents=k, method=arm, c_rmse_clean_mM=3000*np.sqrt(sse/nframes),
                valid_frame_count=nframes, min_c_nd=low, max_c_nd=high, outside_range_currents=outside)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    start = perf_counter()
    protocol = json.loads((HELD / "replay.json").read_text())
    assert protocol["index_sha256"] == pilot.sha(pilot.INDEX)
    for mod in (pilot, pilot.fine_fv, pilot.physics_fv):
        path = Path(mod.__file__)
        assert protocol["code_sha256"][path.name] == pilot.sha(path)
    with np.load(pilot.INDEX) as z:
        sel = np.flatnonzero(z["split"] == "test")[:300]
        ids, chosen, currents, truth = (z[key][sel] for key in ("ids", "chosen", "iota", "theta"))
    assert ids.tolist() == protocol["ids"][:300] and len(set(ids)) == 300
    np.testing.assert_array_equal(chosen, protocol["current_indices"][:300])
    jax = {(int(r["material_id"]), int(r["currents"])): r for r in read(HERE / "jax_reference.csv")}
    assert len(jax) == 600
    arms = ["truth", "jax"] if args.controls_only else ["truth", "jax", "tanh"]
    vectors = {}
    for i, mid in enumerate(ids):
        for k in (1, 3):
            ref = jax[mid, k]
            inputs = dict(truth=truth[i].astype(float), jax=coeff(ref))
            if not args.controls_only:
                new = json.loads((HERE / f"test_tanh/{mid:06d}_{k}.json").read_text())
                assert (new["material_id"], new["currents"], new["order_in_split"]) == (mid, k, i+1)
                assert new["noisy_sha256"] == protocol["sources_sha256"][str(mid)]["Corrected_noisy_data/290_151_noised"]
                np.testing.assert_array_equal(json.loads(new["current_indices"]), chosen[i, :k])
                assert (new["lo"], new["hi"]) == (float(ref["lo"]), float(ref["hi"]))
                inputs["tanh"] = coeff(new)
            vectors[mid, k] = inputs

    def work(i):
        mid = int(ids[i])
        valid, tau, target, hashes = pilot.observations(mid, chosen[i], currents[i], truth[i])
        assert hashes == protocol["sources_sha256"][str(mid)]
        return [simulate(mid, k, name, vec, currents[i], valid, tau, target)
                for k in (1, 3) for name, vec in vectors[mid, k].items()]

    result = work(0)  # Warm up the two compiled functions before running workers.
    with ThreadPoolExecutor(max_workers=args.workers) as threads:
        for n, group in enumerate(threads.map(work, range(1, len(ids))), 2):
            result.extend(group)
            if n % 100 == 0:
                print(f"{n} materials in {perf_counter()-start:.1f} seconds", flush=True)
    assert len(result) == 600*len(arms)
    for k in (1, 3):
        errors = {}
        for arm in arms:
            group = [r for r in result if r["currents"] == k and r["method"] == arm]
            np.testing.assert_array_equal([r["material_id"] for r in group], ids)
            e = errors[arm] = np.array([r["c_rmse_clean_mM"] for r in group])
            print(k, arm, "median, mean, p90, max (mM)", np.median(e), np.mean(e), np.quantile(e, .9), e.max(),
                  "outside [0,2]", sum(r["outside_range_currents"] for r in group))
        if "tanh" in errors:
            diff = errors["tanh"] - errors["jax"]
            print(k, "median paired change mM", np.median(diff), "wins", int((diff < 0).sum()))
    with (HERE / "replay_check.csv").open("w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, fieldnames=list(result[0]))
        out.writeheader()
        out.writerows(result)


if __name__ == "__main__":
    main()
