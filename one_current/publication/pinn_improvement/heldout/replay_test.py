"""Use only the first current's estimated coefficients to predict two unused currents.

Run with the project's CPU NumPy/Numba environment. Default reads per_material.csv.
--from-fits is an alternative once the one-current pass is complete. It reads
the final JSON records and archived 300 standard fits. --partial allows incomplete
inputs and writes separate outputs. --limit N caps the test split for smoke tests.
No fitting, ranking by truth, filtering on simulation accuracy or GPU operations.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import replay as pilot
import numpy as np

BENCH = pilot.INDEX.parent.parent
FNO = BENCH / "corrected_noisy_results/grid290/seed0/gaussian_noisy__1__fno.npz"
STANDARD = BENCH / "pinn290_refinement_results/gaussian_noisy__1__standard__fno__anchor0.npz"
ARMS = ("fno", "baseline", "weak", "balance_joint", "fno_diffusion", "balance_diffusion")
STARTS = ("fno", "weak")


def theta(row):
    v = np.array([float(row[f"theta_{j}"]) for j in range(8)], dtype=float)
    assert np.all((0 <= v) & (v <= 1))
    return v


def estimates(ids, chosen, currents, truth, from_fits):
    """Validate the IDs and held-out split before any forward solves."""
    with np.load(FNO) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        fno = z["theta"].astype(float)
    with np.load(STANDARD) as z:
        np.testing.assert_array_equal(z["ids"], ids[:300])
        np.testing.assert_array_equal(z["current_indices"], chosen[:300, :1])
        np.testing.assert_array_equal(z["theta0"], fno[:300])
        np.testing.assert_array_equal(z["theta_true"], truth[:300])
        assert np.all(z["total_updates"] == 500)
        standard = z["theta"].astype(float)
    source = {str(p.relative_to(BENCH)): pilot.sha(p) for p in (FNO, STANDARD)}
    by_id = {int(mid): {} for mid in ids}
    slots = {int(mid): i for i, mid in enumerate(ids)}
    sources = {}
    if not from_fits:
        path = HERE / "per_material.csv"
        source[path.name] = pilot.sha(path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if int(row["currents"]) != 1 or row["method"] not in ARMS:
                    continue
                mid, method = int(row["material_id"]), row["method"]
                i = slots[mid]
                assert method not in by_id[mid], (mid, method)
                assert int(row["steps"]) == (0 if method in STARTS else 500), (mid, method)
                if "test_order" in row:
                    assert int(row["test_order"]) == i+1
                if "current_indices" in row:
                    np.testing.assert_array_equal(json.loads(row["current_indices"]), chosen[i, :1])
                if "iota" in row:
                    np.testing.assert_array_equal(json.loads(row["iota"]), currents[i, :1])
                if "noisy_sha256" in row and "clean_sha256" in row:
                    pair = (row["clean_sha256"], row["noisy_sha256"])
                    assert sources.setdefault(mid, pair) == pair
                by_id[mid][method] = theta(row)
        assert source[path.name] == pilot.sha(path), "Input CSV changed during read"
    else:
        proto = HERE / "protocol.json"
        meta = json.loads(proto.read_text(encoding="utf-8"))
        np.testing.assert_array_equal(meta["test_ids"], ids)
        assert meta["steps"] == 500 and meta["benchmark"] == "corrected_grid_native_v1"
        assert meta["signature"][pilot.INDEX.name] == pilot.sha(pilot.INDEX)
        source[proto.name] = pilot.sha(proto)
        for i, mid in enumerate(ids.tolist()):
            data = by_id[mid]
            if i < 300:
                data["baseline"] = standard[i]
            for arm in ("balance_joint", "balance_diffusion", "fno_diffusion", "baseline"):
                if arm == "baseline" and i < 300:
                    continue
                p = HERE / "fits/1current" / f"{mid:06d}_{arm}.json"
                if not p.exists():
                    continue
                record = json.loads(p.read_text(encoding="utf-8"))
                assert (record["index"], record["material_id"], record["arm"], record["currents"]) == (i, mid, arm, 1)
                np.testing.assert_array_equal(record["current_indices"], chosen[i, :1])
                np.testing.assert_array_equal(record["iota"], currents[i, :1])
                pair = (record["sources"]["clean"], record["sources"]["gaussian_noisy"])
                assert sources.setdefault(mid, pair) == pair
                init, end = record["rows"]
                assert (init["steps"], end["steps"]) == (0, 500)
                for row in (init, end):
                    assert (row["material_id"], row["currents"]) == (mid, 1)
                data[arm] = theta(end)
                start = "weak" if arm.startswith("balance") else "fno"
                if start in data:
                    np.testing.assert_array_equal(data[start], theta(init))
                else:
                    data[start] = theta(init)
                source[p.relative_to(HERE).as_posix()] = pilot.sha(p)
    for i, mid in enumerate(ids.tolist()):
        data = by_id[mid]
        if "fno" in data:
            # The neural engine round-trips the saved FNO coefficients via float32 logits.
            np.testing.assert_allclose(data["fno"], np.clip(fno[i], 1e-5, 1-1e-5), rtol=0, atol=2e-7)
        if "baseline" in data and i < 300:
            np.testing.assert_allclose(data["baseline"], standard[i], atol=1e-10, rtol=0)
        data["truth"] = truth[i].astype(float)
    return by_id, source, sources


def simulate(i, ids, chosen, currents, truth, vectors):
    mid = int(ids[i])
    # The pilot functions additionally check the native noisy and clean masks,
    # selected currents, source coefficients, time grid and synthetic noise seed.
    valid, tau, target, hashes = pilot.observations(mid, chosen[i], currents[i], truth[i])
    out = {}
    for arm in (*ARMS, "truth"):
        result = pilot.replay(mid, arm, vectors[mid][arm], chosen[i], currents[i], valid, tau, target)
        result["test_order"] = i + 1
        result["negative_currents"] = sum(int(result[f"unused{slot}_min_c_nd"] < 0) for slot in (1, 2))
        result["above_range_currents"] = sum(int(result[f"unused{slot}_max_c_nd"] > 2) for slot in (1, 2))
        out[arm] = result
    for result in out.values():
        for ref in ("baseline", "fno", "weak"):
            result[f"delta_vs_{ref}_mM"] = result["rmse_mM"] - out[ref]["rmse_mM"]
    return out, hashes


def summarize(rows, label):
    n = len({row["material_id"] for row in rows})
    assert len(rows) == n*(len(ARMS)+1)
    any_excursion = {row["material_id"] for row in rows if row["outside_range_currents"]}
    summary = []
    for arm in (*ARMS, "truth"):
        group = [r for r in rows if r["method"] == arm]
        assert len(group) == n
        scores = np.asarray([r["rmse_mM"] for r in group])
        good = [r for r in group if r["material_id"] not in any_excursion]
        metrics = dict(cohort=label, method=arm, n_materials=n, trajectories=2*n,
                       median_mM=float(np.median(scores)), mean_mM=float(np.mean(scores)),
                       p90_mM=float(np.quantile(scores, .9)), max_mM=float(np.max(scores)),
                       worst_material=group[int(np.argmax(scores))]["material_id"],
                       outside_range_materials=sum(r["outside_range_currents"] > 0 for r in group),
                       outside_range_currents=sum(r["outside_range_currents"] for r in group),
                       negative_currents=sum(r["negative_currents"] for r in group),
                       above_range_currents=sum(r["above_range_currents"] for r in group),
                       all_methods_in_range_n=len(good),
                       all_methods_in_range_median_mM=float(np.median([r["rmse_mM"] for r in good])) if good else None)
        for ref in ("baseline", "fno", "weak"):
            delta = np.array([r[f"delta_vs_{ref}_mM"] for r in group])
            metrics[f"wins_vs_{ref}"] = int((delta < 0).sum())
            metrics[f"ties_vs_{ref}"] = int((delta == 0).sum())
            metrics[f"median_paired_delta_vs_{ref}_mM"] = float(np.median(delta))
            metrics[f"all_methods_in_range_wins_vs_{ref}"] = int(sum(r[f"delta_vs_{ref}_mM"] < 0 for r in good))
        summary.append(metrics)
    return summary


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-fits", action="store_true")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--limit", type=int, default=389)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    assert 1 <= args.limit <= 389 and args.workers >= 1
    t0 = perf_counter()
    with np.load(pilot.INDEX) as index:
        select = np.flatnonzero(index["split"] == "test")
        ids, chosen, io, truth = [index[key][select] for key in ("ids", "chosen", "iota", "theta")]
    assert len(ids) == len(set(ids)) == 389
    vectors, provenance, input_hashes = estimates(ids, chosen, io, truth, args.from_fits)
    ready = [i for i in range(args.limit) if set(ARMS) <= vectors[int(ids[i])].keys()]
    if not ready or (not args.partial and len(ready) != args.limit):
        raise RuntimeError(f"Only {len(ready)} / {args.limit} materials have every one-current estimate. Use --partial for a preliminary check.")
    partial = args.partial or args.limit != 389
    prefix = "replay_partial" if partial else "replay"
    rows, hashes = [], {}
    def work(i):
        return simulate(i, ids, chosen, io, truth, vectors)
    def append(i, run):
        out, sha = run
        if ids[i] in input_hashes:
            assert input_hashes[ids[i]] == (sha["clean"], sha["Corrected_noisy_data/290_151_noised"])
        hashes[str(ids[i])] = sha
        rows.extend(out.values())
        if len(hashes) % 50 == 0:
            print(f"Replayed {len(hashes)} / {len(ready)} materials in {perf_counter()-t0:.1f} s", flush=True)
    # Compile both Numba functions on the first material before using threads.
    append(ready[0], work(ready[0]))
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for i, result in zip(ready[1:], workers.map(work, ready[1:])):
            append(i, result)
    n = len(ready)
    assert len(hashes) == n and len(rows) == n * 7
    summary = summarize(rows, "partial" if partial else "test389")
    if not partial:
        summary += summarize([r for r in rows if r["test_order"] <= 300], "benchmark300")
    meta = dict(
        partial=partial, source="fits" if args.from_fits else "per_material.csv",
        ids=ids[ready].tolist(), current_indices=chosen[ready].tolist(), test_materials=n,
        fit="Saved estimates from the first selected corrected-noisy 290 by 151 trajectory only.",
        evaluation="Predict the two additional distinct selected current trajectories per material. Use all valid times, including the initial condition. No fitting. Truth uses the generating coefficients.",
        metric="Pool all valid bins and frames across the two unused currents before taking each material RMSE in mM. All material summaries are unweighted. A win is a strict paired decrease.",
        solver="Production CPU fine_fv.objective, 580 finite-volume cells paired to 290 observations, linearly implicit midpoint. Uses original valid times. Clean target averages 4 of 1160 cells. No averaging of noisy data.",
        bounds="Count trajectories leaving [0,2] even at internal stages. Property arguments are clipped, states are not. All results are retained. The sensitivity subset excludes any material with an excursion by any method, including truth. Production MSE checked independently for every trajectory.",
        trajectories_per_arm=n*2, missing_trajectories=0, summary=summary, sources_sha256=hashes,
        estimates_sha256=provenance, index_sha256=pilot.sha(pilot.INDEX),
        code_sha256={p.name:pilot.sha(p) for p in (Path(__file__),Path(pilot.__file__),
                      Path(pilot.fine_fv.__file__),Path(pilot.physics_fv.__file__))},
        numpy=np.__version__,numba=pilot.numba.__version__,workers=args.workers,elapsed_s=perf_counter()-t0)
    serialized = json.dumps(meta, indent=2, allow_nan=False) + "\n"
    write_csv(HERE / (prefix + ".csv"), rows)
    write_csv(HERE / (prefix + "_summary.csv"), summary)
    tmp = HERE / (prefix + ".json.tmp")
    tmp.write_text(serialized, encoding="utf-8")
    tmp.replace(HERE / (prefix + ".json"))
    for r in summary:
        print(r["cohort"], r["method"], r["n_materials"], "median", round(r["median_mM"],5),
              "mean", round(r["mean_mM"],5), "outside", r["outside_range_currents"],
              "wins vs standard", r["wins_vs_baseline"], "vs weak", r["wins_vs_weak"])
    print(f"{len(rows)*2} trajectories in {perf_counter()-t0:.1f} s. Outputs in {HERE / prefix}*")


if __name__ == "__main__":
    main()
