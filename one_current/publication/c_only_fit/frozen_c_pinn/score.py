"""Score frozen-field transport inversions on each material's observed concentration range."""
import csv
from pathlib import Path
import sys

import numpy as np


OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[4]
REPO = OUT.parents[3]
sys.path.insert(0, str(REPO))
from one_current.clean_gaussian.report import errors
from one_current.clean_gaussian.cohort300_metrics import relative_t_error

INDEX = REPO / "one_current/clean_gaussian/corrected_noisy_results/material_index.npz"
DATA = PROJECT / "latest_synthetic_ml/data/Corrected_noisy_data/290_151_noised"
STAGES = ("initial", "Adam", "L-BFGS")
METRICS = ("D_rel_L2_pct", "t_RMSE", "t_rel_L2_pct", "theta_RMSE", "theta_D_RMSE", "theta_t_RMSE")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def comparison_data():
    with np.load(INDEX) as idx:
        sel = np.flatnonzero(idx["split"] == "val")[:8]
        ids, current_indices = idx["ids"][sel], idx["chosen"][sel]
        indexed_truth = idx["theta"][sel]
    c_scores = {(int(r["material_id"]), int(r["currents"])): r
                for r in read(OUT.parent / "lbfgs_continuation/measurements.csv") if r["status"] != "running"}
    assert len(c_scores) == 16
    references = {}
    for number, mid in enumerate(ids):
        source, = DATA.glob(f"*/samples/material_{mid:06d}.npz")
        with np.load(source) as z:
            truth = np.r_[z["D_coefficients_01"], z["t_plus_coefficients_01"]]
            np.testing.assert_array_equal(truth, indexed_truth[number])
            np.testing.assert_array_equal(z["noise_seed"], [20261124, 290, mid])
            for k in (1, 3):
                chosen = current_indices[number, :k]
                c = z["concentration_nd"][chosen][z["valid_time_mask"][chosen]]
                assert c.shape[-1] == 290 and np.isfinite(c).all()
                references[int(mid), k] = (truth, float(c.min()), float(c.max()), c_scores[int(mid), k])
    return ids, references


def coefficient_scores(theta, truth):
    def rmse(x):
        return np.sqrt(np.mean(x**2, axis=1))
    difference = theta - truth
    return rmse(difference), rmse(difference[:, :4]), rmse(difference[:, 4:])


def check_curve_scores(theta, true, lo, hi, d_metric, t_metric, tr_metric):
    # Independently reconstruct the Bernstein polynomials by de Casteljau interpolation.
    u = np.linspace(max(lo, 0), min(hi, 2), 301)[:, None] / 2
    def polynomial(controls):
        p = np.broadcast_to(controls, (len(u), 4))
        while p.shape[1] > 1:
            p = (1-u)*p[:, :-1] + u*p[:, 1:]
        return p.ravel()
    d, d_true = [1.e-12 * 20**polynomial(x[:4]) for x in (theta, true)]
    t, t_true = [-.25 + 1.25*polynomial(x[4:]) for x in (theta, true)]
    np.testing.assert_allclose([d_metric, t_metric, tr_metric], [
        100*np.linalg.norm(d-d_true)/np.linalg.norm(d_true), np.sqrt(np.mean((t-t_true)**2)),
        100*np.linalg.norm(t-t_true)/np.linalg.norm(t_true)], rtol=1.e-10, atol=1.e-10)


def score(raw, ids, refs):
    expected = {(int(mid), k, s, stage) for mid in ids for k in (1, 3)
                for s in ("center", "fno") for stage in STAGES}
    keys = [(int(r["material_id"]), int(r["currents"]), r["start"], r["stage"]) for r in raw]
    assert len(keys) == len(expected) and set(keys) == expected, "Incomplete stage records"
    theta = np.array([[float(row[f"theta_{j}"]) for j in range(8)] for row in raw])
    assert np.isfinite(theta).all() and np.all((theta >= 0) & (theta <= 1))
    truth, lo, hi = [np.array([refs[key[:2]][n] for key in keys]) for n in range(3)]
    np.testing.assert_allclose(lo, [float(row["lo"]) for row in raw], atol=1.e-7)
    np.testing.assert_allclose(hi, [float(row["hi"]) for row in raw], atol=1.e-7)
    d, t = errors(theta, truth, lo, hi)
    tr = relative_t_error(t, truth, lo, hi)
    coeff, d_coeff, t_coeff = coefficient_scores(theta, truth)
    with np.load(OUT / "starts.npz") as archive:
        np.testing.assert_array_equal(archive["ids"], ids)
        fno = {(int(mid), k): archive[f"theta{k}"][i].copy() for i,mid in enumerate(ids) for k in (1,3)}
    scored = {}
    for i, (key, row) in enumerate(zip(keys, raw)):
        mid, k, start, stage = key
        check_curve_scores(theta[i], truth[i], lo[i], hi[i], d[i], t[i], tr[i])
        if stage == "initial" and start == "center":
            np.testing.assert_allclose(theta[i], .5, atol=1.e-7)
        if stage == "initial" and start == "fno":
            np.testing.assert_allclose(theta[i], np.clip(fno[mid,k],1.e-5,1-1.e-5), atol=1.e-6)
        # Validation that the frozen field survived every fitting stage.
        saved = refs[mid,k][3]
        for target in ("noisy","clean"):
            np.testing.assert_allclose(float(row[f"c_rmse_{target}_mM"]), float(saved[f"{target}_rmse_mM"]), atol=.004, rtol=0)
        np.testing.assert_allclose(float(row["physics"]), sum(float(row[f]) for f in ("pde","vol","bc")), rtol=1.e-5)
        np.testing.assert_allclose(float(row["truth_physics"]), sum(float(row["truth_"+f]) for f in ("pde","vol","bc")), rtol=1.e-5)
        metrics = dict(zip(METRICS, map(float, (d[i],t[i],tr[i],coeff[i],d_coeff[i],t_coeff[i]))))
        scored[key] = dict(material_id=mid,currents=k,start=start,stage=stage, **metrics)
        scored[key].update({f"truth_{j}":truth[i,j] for j in range(8)})
        scored[key].update({f"abs_error_{j}":abs(theta[i,j]-truth[i,j]) for j in range(8)})
        scored[key].update({f"signed_error_{j}":theta[i,j]-truth[i,j] for j in range(8)})
        scored[key].update({c:v for c,v in row.items() if c not in scored[key]})
    return scored


def summarize(scored, ids):
    summary, coefficient_rows = [], []
    for k in (1,3):
        for start in ("center","fno"):
            initial = [scored[int(mid), k, start, "initial"] for mid in ids]
            def values(rows, name):
                return np.array([float(row[name]) for row in rows])
            for stage in STAGES:
                group = [scored[int(mid), k, start, stage] for mid in ids]
                record = dict(currents=k,start=start,stage=stage,materials=len(group))
                for name in (*METRICS, "physics","truth_physics","pde","vol","bc","vdata","objective",
                             "stage_seconds","total_seconds","iterations","closure_evaluations",
                             "c_rmse_clean_mM","c_rmse_noisy_mM"):
                    array = values(group, name)
                    record[name] = np.median(array)
                    if name in (*METRICS, "physics","objective"):
                        record[name+"_improved_vs_start"] = int(np.sum(array < values(initial,name)))
                wins = [(float(r["D_rel_L2_pct"]) < float(i["D_rel_L2_pct"]) and
                         float(r["t_RMSE"]) < float(i["t_RMSE"])) for r,i in zip(group,initial)]
                record["both_curves_improved_vs_start"] = sum(wins)
                record["physics_lower_than_truth_same_fields"] = int(np.sum(values(group,"physics") < values(group,"truth_physics")))
                summary.append(record)
                for j in range(8):
                    coefficient_rows.append(dict(currents=k,start=start,stage=stage,
                        coefficient=("D" if j<4 else "t") + str(j%4+1),
                        median_normalized_abs_error=np.median(values(group,f"abs_error_{j}")),
                        median_normalized_signed_error=np.median(values(group,f"theta_{j}")-values(group,f"truth_{j}")),
                        improved_vs_start=int(np.sum(values(group,f"abs_error_{j}")<values(initial,f"abs_error_{j}")))))
    return summary, coefficient_rows


if __name__ == "__main__":
    ids, refs = comparison_data()
    scored = score(read(OUT/"measurements.csv"), ids, refs)
    summary, coefficients = summarize(scored,ids)
    write(OUT/"material_scores.csv", list(scored.values()))
    write(OUT/"cohort_summary.csv", summary)
    write(OUT/"coefficient_summary.csv", coefficients)
    print(f"Verified {len(scored)} observed-range curve and coefficient scores")
