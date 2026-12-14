"""Score frozen saved 290-grid fields at fitted and true transport, without fitting."""
import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

PACKET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKET.parents[1]))
from one_current.clean_gaussian import pinn290_refinement as run
from one_current.clean_gaussian.pinn_benchmark import engine

METHODS = {"standard": 500, "correction_w1": 125}


def score(n, device):
    cohort = run.cohort()
    rows = []
    for k in (1, 3):
        domain = "gaussian_noisy"
        _, _, suffix, provenance = run.context(domain, k, "fno", 0, "start")
        published = {}
        for method in METHODS:
            with np.load(run.RESULTS / f"{domain}__{k}__{method}__fno__{suffix}.npz") as z:
                np.testing.assert_array_equal(z["ids"], cohort["ids"][:300])
                published[method] = z["theta"][:n].copy()
        for i, mid in enumerate(cohort["ids"][:n]):
            path = run.checkpoint(domain, k, "fno", suffix, mid)
            pack = torch.load(path, weights_only=True, map_location="cpu")
            obs, _, js, stats = run.observation(i, domain, k)
            assert pack["id"] == mid and pack["total_updates"] == 500
            assert pack["provenance"] == dict(provenance, source_file_sha256=run.file_hash(run.source_files(domain)[mid]))
            np.testing.assert_array_equal(js, pack["current_indices"])
            state = {key: torch.as_tensor(val, dtype=torch.bool if key in ("mask", "vmask") else torch.float32,
                                          device=device) for key, val in stats.items()}
            points = torch.stack([
                torch.quasirandom.SobolEngine(2, scramble=True, seed=27641 + 10 * int(mid) + j).draw(2048)
                for j in range(k)]).to(device)
            x = points[..., 0]
            t = state["end_times"][:, None] * (state["s_lo"] + (1 - state["s_lo"]) * points[..., 1]).square()
            grid = engine.ObsGrid(np.arange(obs.shape[1]), 290, 2)
            loss = engine.Losses("cv", torch.float32, device, n_res=2048, obs=grid, n_times=6, n_cells=12)
            loss.use_vdata = True
            for method, step in METHODS.items():
                shot = pack[method]["shots"][step]
                p = run.cv.tree_map(shot["params"], lambda a: a[0].to(device))
                np.testing.assert_allclose(torch.sigmoid(p["phi"]).cpu(), published[method][i], atol=1e-6)
                truth = torch.as_tensor(cohort["theta"][i], dtype=torch.float32, device=device)
                vals = {}
                with torch.no_grad():
                    for label, phi in (("fit", p["phi"]), ("truth", torch.logit(truth))):
                        _, terms = loss.loss_cv(p | {"phi": phi}, state, x, t)
                        for key in ("pde", "vol", "bc", "data", "vdata"):
                            vals[f"{label}_{key}"] = float(terms[key])
                        vals[f"{label}_physics"] = sum(vals[f"{label}_{key}"] for key in ("pde", "vol", "bc"))
                for key in ("data", "vdata"):
                    assert np.isclose(vals[f"fit_{key}"], vals[f"truth_{key}"], rtol=1e-6)
                np.testing.assert_allclose(np.sqrt(vals["fit_data"]) * stats["sigma"], shot["c"], rtol=1e-4, atol=1e-7)
                np.testing.assert_allclose(np.sqrt(vals["fit_vdata"]) * 1e-3 * stats["vscale"], shot["v"], rtol=2e-4, atol=1e-7)
                assert np.isfinite(list(vals.values())).all()
                rows.append(dict(material_id=int(mid), currents=k, method=method, total_updates=500,
                                 start="native_FNO", dataset_revision=provenance["dataset_revision"],
                                 anchor_weight=0, interior_points_per_current=2048, wall_times_per_current=256, **vals))
            if i+1 == n or (i+1) % 50 == 0:
                print(f"{i+1}/{n} materials at {k} current(s)", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materials", type=int, choices=range(1, 301), default=8, metavar="N")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    start = perf_counter()
    rows = score(args.materials, args.device)
    outfile = PACKET / "tables" / f"pinn_fixed_truth_290_n{args.materials}.csv"
    with outfile.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for k in (1, 3):
        for method in METHODS:
            group = [r for r in rows if r["currents"] == k and r["method"] == method]
            cols = ("truth_physics", "fit_physics", "truth_pde", "truth_vol", "truth_bc")
            print(k, method, {c: np.median([r[c] for r in group]) for c in cols},
                  "fit lower", sum(r["fit_physics"] < r["truth_physics"] for r in group))
    print(f"Checked {len(rows)} fitted fields in {perf_counter()-start:.1f} s")


if __name__ == "__main__":
    main()
