"""Read-only CPU audit of the frozen-protocol test runs.

Run python -B audit.py after training. Use --partial for an active job.
Use --fields N to independently reconstruct the first N saved fields per
arm/current count (CPU PyTorch loading, NumPy evaluation). Default is 2.
No fitting, checkpoint rewriting, or imports of the training modules.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent
PROJECT = ROOT.parents[4]
BENCH = ROOT.parents[2] / "clean_gaussian"
NOISE = BENCH / "corrected_noisy_results"
INDEX = NOISE / "material_index.npz"
DATA = PROJECT / "latest_synthetic_ml/data"
FNO = {k: NOISE / f"grid290/seed0/gaussian_noisy__{k}__fno.npz" for k in (1, 3)}
ARMS = ("balance_joint", "balance_diffusion", "fno_diffusion", "baseline")
CURVES = ("D_rel_L2_pct", "t_RMSE", "t_rel_L2_pct", "theta_RMSE")
FIELDS = ("c_rmse_clean_mM", "c_rmse_wall_clean_mM", "c_rmse_noisy_mM", "c_rmse_wall_noisy_mM")
TIMES = ("initialization_s", "train_s", "total_s")
THETA = tuple(f"theta_{i}" for i in range(8))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cohort():
    protocol = read(ROOT / "protocol.json")
    inputs = [ROOT / "run_test.py", PILOT / "balance.py", PILOT / "diffusion.py", PILOT / "baseline.py",
              BENCH.parent / "pinn_runs/solver_pinn.py", BENCH / "pinn290_refinement.py",
              INDEX, PILOT.parent / "c_only_fit/fit.py", *FNO.values()]
    hashes = {p.name: digest(p) for p in inputs}
    require(hashes == protocol["signature"], "Source or archive hash mismatch")
    with np.load(INDEX) as z:
        test = z["split"] == "test"
        ids, chosen, iota, truth = (z[key][test] for key in ("ids", "chosen", "iota", "theta"))
        pilot = z["ids"][z["split"] == "val"][:8].tolist()
        require(len(set(z["ids"])) == len(test) and len(ids) == 389, "Invalid material split")
    require(ids.tolist() == protocol["test_ids"] and protocol["nested_test"] == 300, "Unexpected test order")
    require(tuple(protocol["arms"]) == ARMS and protocol["benchmark"] == "corrected_grid_native_v1", "Protocol")
    for arm in ARMS:
        p = read(PILOT / arm / "protocol.json")
        require(p["method"] == arm and p["ids"] == pilot and p["index_sha256"] == hashes[INDEX.name], arm)
        require(protocol["steps"] == p["steps"] == 500 and protocol["training"] == p["settings"], arm)
        require(p["code_sha256"] == hashes["baseline.py"] and p["solver_sha256"] == hashes["solver_pinn.py"], arm)
        require(p["tf32"] == protocol["TF32"] == False and
                all(p[x] == protocol[x] for x in ("torch", "device", "dtype")), arm)
        if arm.endswith("diffusion"):
            require(p["trial_sha256"] == hashes["diffusion.py"] and p["modes"] == 12, arm)
        if arm == "balance_diffusion":
            require(p["balance_sha256"] == hashes["balance.py"], arm)
    fno = {}
    for k, path in FNO.items():
        meta = read(path.with_suffix(".json"))
        expect = dict(dataset_revision=protocol["benchmark"], source_grid=[290, 151],
                      currents=k, seed=0, architecture="fno", domain="gaussian_noisy", n_test=389)
        require(all(meta[name] == val for name, val in expect.items()), path)
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"], ids)
            require(z["theta"].shape == (389, 8) and np.all((z["theta"] >= 0) & (z["theta"] <= 1)), path)
            fno[k] = dict(theta=z["theta"].astype(float).clip(1e-5, 1-1e-5), lo=z["lo"], hi=z["hi"])
        archive = BENCH / f"pinn290_refinement_results/gaussian_noisy__{k}__standard__fno__anchor0.npz"
        with np.load(archive) as z:
            for col, expected in dict(ids=ids, current_indices=chosen[:, :k], theta_true=truth,
                                      theta0=fno[k]["theta"], lo=fno[k]["lo"], hi=fno[k]["hi"]).items():
                np.testing.assert_array_equal(z[col], expected[:300])
            require(np.all(z["total_updates"] == 500), archive)
            fno[k]["archived_frames"] = z["valid_frames"]
    return ids, chosen, iota, truth, fno


def observations(mid, js, ions, inventory):
    require(len(set(js)) == 3, mid)
    hashes = {}
    for domain, size in [("gaussian_noisy", 290), ("clean", 1160)]:
        source = inventory[domain][mid]
        hashes[domain] = digest(source)
        with np.load(source) as z:
            require(int(z["material_sample_id"]) == mid, source)
            np.testing.assert_array_equal(z["iota"][js], ions)
            np.testing.assert_array_equal(z["x_faces_nd"], np.linspace(0, 1, size+1))
            y = z["concentration_nd"][js]
            require(y.shape == (3, 151, size), source)
            if domain == "gaussian_noisy":
                np.testing.assert_array_equal(z["noise_seed"], [20261124, 290, mid])
                mask, times, noisy = z["valid_time_mask"][js].astype(bool), z["tau"], y.astype(float)
                require(np.all(mask.sum(1) >= 2) and np.all(np.diff(times) > 0), source)
                np.testing.assert_array_equal(mask, np.arange(151)[None, :] < mask.sum(1)[:, None])
            else:
                np.testing.assert_array_equal(z["valid_time_mask"][js], mask)
                np.testing.assert_array_equal(z["tau"], times)
                clean = y.reshape(3, 151, 290, 4).mean(-1, dtype=float)
            require(np.isfinite(y[mask]).all() and np.isnan(y[~mask]).all(), source)
    return noisy, clean, mask, times, hashes


def basis(c):
    u = np.clip(c / 2, 0, 1)
    return np.stack([(1-u)**3, 3*u*(1-u)**2, 3*u**2*(1-u), u**3], axis=-1)


def properties(row, truth, lo, hi):
    B = basis(np.linspace(max(0, lo), min(2, hi), 301))
    theta = np.array([row[key] for key in THETA])
    require(np.all((theta >= 0) & (theta <= 1)), "Out-of-bounds theta")
    D, Dt = [20.**(B @ a[:4]) for a in (theta, truth)]
    t, tt = [1.25*(B @ a[4:])-.25 for a in (theta, truth)]
    rms = lambda a: np.sqrt(np.mean(a*a))
    metrics = [100*rms(D-Dt)/rms(Dt), rms(t-tt), 100*rms(t-tt)/rms(tt), rms(theta-truth)]
    np.testing.assert_allclose([row[key] for key in CURVES], metrics, rtol=1e-9, atol=1e-11)
    return theta


def check_integral(record, start, y, mask, times, ions):
    """Evaluate the integral fit objective directly at faces, without the training matrices."""
    logs = record["prefit"]
    theta = np.array(record["theta0"])
    values = np.stack([start, theta])
    coeff = np.array([.084741, .218525, .431779, .698133])
    mass = .28709*3000
    solvent = lambda c: 1000 + 1500*(basis(c) @ coeff) - mass*c
    grid = np.linspace(0., 2., 401)
    diffusivities = .1 * 20.**(values[:, :4] @ basis(grid).T)
    weights = np.sin(np.pi*np.outer(np.arange(1, 290)/290, np.arange(1, 9)))
    norm2 = 1e-6*np.sum((values-start)**2, axis=1)
    for traj, valid, cur in zip(y, mask, ions):
        tau = times[valid]
        c = traj[valid]
        c = c + (1-c.mean(axis=1, keepdims=True))
        cf = (c[:, 1:] + c[:, :-1]) / 2
        u = np.clip(cf/2, 0, 1)
        rho_c = 2250 * (np.stack([(1-u)**2, 2*u*(1-u), u**2], axis=-1) @ np.diff(coeff))
        alpha = 1 + cf*(mass-rho_c)/solvent(cf)
        ratio = cf/solvent(cf)
        incF = np.cumsum(np.diff(solvent(c), axis=0), axis=1)[:, :-1]/290
        incS = np.cumsum(np.diff(c, axis=0), axis=1)[:, :-1]/290
        incH = (incS - incF*(ratio[:-1]+ratio[1:])/2) @ weights/290
        for j, z in enumerate(values):
            D = np.interp(cf, grid, diffusivities[j])
            flux = D*alpha*np.diff(c, axis=1) + cur*1.25*(basis(cf) @ (1-z[4:]))/290
            projection = flux @ weights
            change = .5*np.diff(tau)[:, None]*(projection[1:]+projection[:-1])-incH
            e = np.vstack((np.zeros(8), np.cumsum(change, axis=0)))
            e -= e.mean(axis=0)
            norm2[j] += np.mean(e**2)/(len(ions)*(cur*(tau[-1]-tau[0]))**2)
    # The recorded optimum is before clipping, so avoid requiring equality at box limits.
    np.testing.assert_allclose(np.sqrt(norm2[0]), logs["initial"], rtol=1e-8, atol=1e-12)
    if np.all((theta > 1e-5) & (theta < 1-1e-5)):
        np.testing.assert_allclose(np.sqrt(norm2[1]), logs["final"], rtol=1e-8, atol=1e-12)
    else:
        require(abs(np.sqrt(norm2[1])-logs["final"]) < 1e-5, "Clipped prefit objective mismatch")


def check_field(path, record, y, clean, mask, times, ions):
    """Independent float64 replay of the final concentration network at both Gauss points."""
    import torch
    saved = torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu")
    states = saved.pop("weights")
    saved["diagnostics"] = {str(key): value for key, value in saved["diagnostics"].items()}
    require(saved == record and set(states) == {0, 375, 500}, path)
    for step, state in states.items():
        params = [state["phi"], *[a for field in ("c", "v") for wb in state[field] for a in wb]]
        require(sum(p.numel() for p in params) == 9100 and all(np.isfinite(p.numpy()).all() for p in params), path)
    row = record["rows"][1]
    theta = np.array([row[key] for key in THETA])
    np.testing.assert_allclose(states[500]["phi"].sigmoid().numpy()[0], theta, atol=2e-7, rtol=0)
    i, n = np.where(mask)
    t = times[n, None]
    s = np.sqrt(t / t.max())
    current = ions[i, None]
    x = ((np.arange(290)[:, None]+.5+np.array([-1, 1])/(2*np.sqrt(3)))/290).reshape(1, -1)
    data = np.stack(np.broadcast_arrays(2*x-1, 2*s-1, current/5), axis=-1)
    for j, (W, bias) in enumerate(states[500]["c"]):
        data = data @ W[0].numpy() + bias[0].numpy()
        if j < 3:
            data = np.tanh(data)
    field = s*data[..., 0]
    if record["arm"].endswith("diffusion"):
        d0 = .1*20**(basis(np.array(1.)) @ theta[:4])
        amp = 1.25*(1-basis(np.array(1.)) @ theta[4:])/(d0*1.6084332482042574)
        rates = (np.arange(1, 25, 2)*np.pi)**2
        tail = np.exp(-(25*np.pi)**2*d0*t)
        H = (.5-x)*(1-tail) - (np.exp(-rates*d0*t)-tail) @ (4*np.cos(np.sqrt(rates)[:, None]*x)/rates[:, None])
        field = current*(amp*H + field/5)
    pred = 1 + field.reshape(len(i), 290, 2).mean(axis=2)
    actual = []
    for target in (clean, y):
        sq = (pred-target[mask])**2
        actual.extend([3000*np.sqrt(np.mean(sq)), 3000*np.sqrt(np.mean(np.column_stack((sq[:, :29], sq[:, -29:]))))])
    np.testing.assert_allclose([row[key] for key in FIELDS], actual, rtol=1e-5, atol=.01)


def main(partial, fields):
    ids, chosen, iota, truth, fno = cohort()
    inventory = {key: {int(p.stem.split("_")[-1]): p for p in folder.glob("*/samples/material_*.npz")}
                 for key, folder in (("gaussian_noisy", DATA / "Corrected_noisy_data/290_151_noised"),
                                     ("clean", DATA / "clean"))}
    expected = {ROOT / f"fits/{k}current/{mid:06d}_{arm}.json": (i, k, arm)
                for i, mid in enumerate(ids) for k in (1, 3) for arm in ARMS if arm != "baseline" or i >= 300}
    present = set((ROOT / "fits").rglob("*.json"))
    require(present and present <= expected.keys(), f"Unexpected inventory {present-expected.keys()}")
    if not partial and present != expected.keys():
        missing = sorted(expected.keys()-present)
        raise ValueError(f"Missing {len(missing)} of {len(expected)} fits, first missing {missing[0]}")
    counts, statuses, checks = Counter(), Counter(), Counter()
    grouped = [[] for _ in ids]
    for file in sorted(present):
        grouped[expected[file][0]].append(file)
    for i, mid in enumerate(ids):
        files = grouped[i]
        if not files:
            continue
        noisy, clean, valid, times, hashes = observations(mid, chosen[i], iota[i], inventory)
        shared = {}
        for path in files:
            _, k, arm = expected[path]
            y, mask, ions = noisy[:k], valid[:k], iota[i, :k]
            lo, hi = y[mask].min(), y[mask].max()
            frames = mask.sum(1).tolist()
            require((lo, hi) == (fno[k]["lo"][i], fno[k]["hi"][i]), path)
            if i < 300:
                np.testing.assert_array_equal(frames, fno[k]["archived_frames"][i])
            record = read(path)
            require(path.with_suffix(".pt").is_file(), path)
            expected_meta = dict(index=i, arm=arm, material_id=mid, currents=k, sources=hashes,
                                 current_indices=chosen[i, :k].tolist(), iota=ions.tolist())
            require(all(record[key] == v for key, v in expected_meta.items()), path)
            integral = arm.startswith("balance")
            theta0 = np.array(record["theta0"])
            require(theta0.shape == (8,) and np.all((theta0 >= 1e-5) & (theta0 <= 1-1e-5)), path)
            pre = record["prefit"]
            if integral:
                require((pre["material_id"], pre["currents"]) == (mid, k) and
                        json.loads(pre["current_values"]) == ions.tolist(), path)
                require(0 < pre["njev"] <= pre["nfev"] <= 80 and pre["status"] in range(5) and
                        np.isfinite(pre["initial"]) and 0 <= pre["final"] <= pre["initial"]+1e-12, path)
                require(pre["status"] > 0 or pre["nfev"] == 80, path)
                if k not in shared:
                    check_integral(record, fno[k]["theta"][i], y, mask, times, ions)
                    statuses[pre["status"]] += 1
                    shared[k] = (theta0, pre)
                np.testing.assert_array_equal(theta0, shared[k][0])
                require(pre == shared[k][1], path)
            else:
                require(pre is None, path)
                np.testing.assert_array_equal(theta0, fno[k]["theta"][i])
            diag = record["diagnostics"]
            require(set(diag) == {"0", "375", "500"} and all(
                np.isfinite(v) and v >= 0 for h in diag.values() for v in h.values()), path)
            rows = record["rows"]
            require(len(rows) == 2 and rows[0]["initialization_s"] == rows[1]["initialization_s"], path)
            for row, stage, step in zip(rows, ("initial", "final"), (0, 500)):
                require((row["material_id"], row["currents"], row["stage"], row["steps"],
                         json.loads(row["valid_frames"]), row["lo"], row["hi"]) ==
                        (mid, k, stage, step, frames, lo, hi), path)
                require(all(np.isfinite(row[key]) and row[key] >= 0 for key in (*CURVES, *FIELDS, *TIMES, "v_rmse_nd")), path)
                require((row["train_s"] > 0) == (step == 500) and (row["initialization_s"] > 0) == integral and
                        row["train_s"]+row["initialization_s"] == row["total_s"], path)
                require(row["v_rmse_nd"] == diag[str(step)]["v"], path)
                np.testing.assert_allclose(row["c_rmse_noisy_mM"], 3000*diag[str(step)]["c"], atol=.003, rtol=1e-7)
                theta = properties(row, truth[i], lo, hi)
                if step == 0:
                    np.testing.assert_allclose(theta, theta0, atol=2e-7, rtol=0)
            if checks[k, arm] < fields:
                check_field(path, record, y, clean[:k], mask, times, ions)
                checks[k, arm] += 1
            counts[k, arm] += 1
    print(f"Verified {len(present)}/{len(expected)} new fits, {2*len(present)} stage scores, {sum(checks.values())} CPU field checks.")
    for k in (1, 3):
        print(f"{k} current(s)", {arm: counts[k, arm] for arm in ARMS})
    print("Distinct integral estimates by least-squares status", dict(statuses), "including evaluation caps", statuses[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Audit only JSONs present when the check starts.")
    parser.add_argument("--fields", type=int, default=2, help="Recompute concentration metrics for N checkpoints per arm and k.")
    args = parser.parse_args()
    main(args.partial, args.fields)
