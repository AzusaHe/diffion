"""Pair center and cached FNO starts on the original one-current hybrid test set."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import platform
import time

import experiment as exp  # sets one BLAS thread before loading NumPy
from experiment import field, np
import scipy
from test_split import ARMS

HERE = exp.HERE
OUT = HERE / "start_comparison"
PROTOCOL = json.loads((HERE / "protocols/test_no_prior.json").read_text())
CFG = ARMS["no_prior"]
assert CFG == PROTOCOL["settings"] and CFG["ridge"] == 0
KEYS = ("D_rel_L2_pct", "t_RMSE", "t_rel_L2_pct", "theta_RMSE")


def pair(i):
    ids, js, io, truth, starts = exp.cohort("test")
    mid, measurements, dt, digest = exp.read("test", i)
    data = measurements[:1]
    current, y = data[0]
    t, ix, co = field.mesh(CFG["extra"], CFG["sub"], CFG["order"], dt)
    # The same measured field is projected by field.fit in both runs.
    # Alternating the order balances warm cache effects for the two starts.
    init = [("center", np.full(8, .5)), ("fno", starts[1][i])]
    records = {}
    for order, (name, start) in enumerate(init[::-1] if i % 2 else init, 1):
        tic = time.perf_counter()
        theta, pred, hist, traj = field.fit(data, dt, start, **CFG)
        elapsed = time.perf_counter() - tic
        z = traj[0][0]
        assert z.shape == (ix[len(y)-1], CFG["n"])
        assert np.all((0 <= theta) & (theta <= 1))
        residual = float(abs(field.system(z, co[:len(z)], current, theta, CFG["a"])[0]).max())
        c = field.spatial(z, CFG["a"])[1]
        scores = exp.scoring("test", i, 1, theta, pred, data)
        assert np.isfinite(list(scores.values()) + [residual, elapsed]).all()
        before = exp.scores(start, truth[i], scores["lo"], scores["hi"])
        records[name] = dict(material_id=mid, order_in_split=i+1, benchmark300=int(i < 300),
            start=name, run_order=order, current_index=int(js[i, 0]), iota=current,
            valid_frames=len(y), noisy_sha256=digest,
            **{"initial_"+k:v for k,v in zip(KEYS,before)}, **scores,
            fit_s=elapsed, iterations=len(hist), residual_final=residual,
            step_last=hist[-1][2], converged=bool(residual < 1e-7 and hist[-1][2] < 1e-6),
            min_collocation_c=c.min(), max_collocation_c=c.max(),
            **{f"start_{j}":v for j,v in enumerate(start)},
            **{f"theta_{j}":v for j,v in enumerate(theta)})
    return records["center"], records["fno"]


def write_csv(name, records):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    ids = exp.cohort("test")[0]
    assert ids.tolist() == PROTOCOL["ids"] and len(ids) == 389
    origin = exp.INDEX.parent/"grid290/seed0/gaussian_noisy__1__fno.npz"
    for src in (origin, exp.INDEX):
        assert exp.sha(src) == PROTOCOL["hashes"][src.name]
    ref = {int(r["material_id"]): r for r in exp.rows(HERE / "per_material.csv")
           if r["method"] == "no_prior" and r["currents"] == "1"}
    assert set(ref) == set(ids)
    results = []
    workers = PROTOCOL["workers"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (center, fno) in enumerate(pool.map(pair, range(len(ids)))):
            old = ref[int(ids[i])]
            assert center["material_id"] == fno["material_id"] == int(ids[i])
            assert fno["noisy_sha256"] == old["noisy_sha256"]
            assert json.loads(old["current_indices"]) == [fno["current_index"]]
            assert json.loads(old["valid_frames"]) == [fno["valid_frames"]]
            for k in ("lo","hi"):
                assert float(old[k]) == center[k] == fno[k]
            results.extend([center,fno])
            if (i+1) % 100 == 0 or i+1 == len(ids):
                print(i+1, "pairs fitted", flush=True)
    OUT.mkdir(exist_ok=True)
    write_csv("per_material.csv", results)
    cols = [*KEYS, "c_rmse_clean_mM", "c_rmse_wall_clean_mM", "c_rmse_noisy_mM",
            "fit_s","iterations","residual_final","step_last","mass_defect"]
    summaries = []
    for n in (300,389):
        for name in ("center", "fno"):
            sub = [r for r in results if r["start"] == name and r["order_in_split"]<=n]
            assert len(sub)==n
            row = dict(n=n, start=name, converged=sum(r["converged"] for r in sub),
                       at_limit=sum(r["iterations"]==CFG["iters"] for r in sub))
            for k in ["initial_"+k for k in KEYS] + cols:
                values = np.array([r[k] for r in sub])
                for p in (10,50,90):
                    row[f"p{p}_{k}"] = np.percentile(values,p)
                row[f"mean_{k}"] = values.mean()
            print(n, name, row["converged"], *(row["p50_"+k] for k in (*KEYS,"fit_s","iterations")))
            summaries.append(row)
    write_csv("summary.csv", summaries)
    control = [r for r in results if r["start"]=="fno"]
    replay = {k:max(abs(float(ref[x["material_id"]][k])-x[k]) for x in control)
              for k in [*KEYS, "iterations", "residual_final", *[f"theta_{i}" for i in range(8)]]}
    print("FNO replay maximum deviations",replay)
    protocol = dict(settings=CFG,source=PROTOCOL["source"], selected_current="chosen[:,0]",
        test_materials=len(ids),workers=workers,python=platform.python_version(),
        numpy=np.__version__,scipy=scipy.__version__,
        timing="CPU wall time inside field.fit per worker, one BLAS thread. Excludes I/O, scoring and FNO inference.",
        order="Center first on odd test positions (1-based), FNO first on even positions.",
        replay_max_abs_diff=replay,
        hashes={s.name:exp.sha(s) for s in (origin,exp.INDEX,HERE/"field.py",HERE/"experiment.py",HERE/"compare_starts.py")})
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
