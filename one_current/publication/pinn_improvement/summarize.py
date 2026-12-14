"""Validate pilot outputs and report unweighted material summaries. No model calls.

All times are incremental to a cached FNO prediction. The standalone weak
initializer uses its balance_joint measurement, not a second observation from
balance_diffusion. Timings for each final fit use its own measured callback.
"""
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
INDEX = ROOT.parents[1]/"clean_gaussian/corrected_noisy_results/material_index.npz"
STARTS = ROOT.parent/"c_only_fit/frozen_c_pinn/starts.npz"
CASES = ("baseline", "balance_joint", "balance_scaled", "fno_diffusion", "balance_diffusion")
METHODS = ("fno", "weak", *CASES)
PROPERTIES = ("D_rel_L2_pct","t_RMSE","t_rel_L2_pct","theta_RMSE")
FIELDS = ("c_rmse_clean_mM","c_rmse_wall_clean_mM","c_rmse_noisy_mM","c_rmse_wall_noisy_mM","v_rmse_nd")
TIMES = ("initialization_s","train_s","total_s")
THETA = tuple(f"theta_{j}" for j in range(8))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def save(filename, rows):
    path = ROOT / filename
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def verify_curves(r, truth):
    # Independently evaluate both Bernstein curves on each arm's own noisy range.
    u = np.linspace(max(0,r["lo"])/2, min(2,r["hi"])/2, 301)
    check(u[0]<u[-1],"Empty concentration interval")
    b = np.column_stack(((1-u)**3,3*u*(1-u)**2,3*u*u*(1-u),u**3))
    theta = np.array([r[key] for key in THETA])
    check(np.all((0<=theta)&(theta<=1)),"Invalid normalized coefficients")
    d,dt = (20**(b@x[:4]) for x in (theta,truth))
    t,tt = (1.25*(b@x[4:])-.25 for x in (theta,truth))
    norm = np.linalg.norm
    expected = (100*norm(d-dt)/norm(dt),norm(t-tt)/np.sqrt(301),
                100*norm(t-tt)/norm(tt),norm(theta-truth)/np.sqrt(8))
    np.testing.assert_allclose([r[key] for key in PROPERTIES],expected,rtol=1.e-9,atol=1.e-11)


def validate():
    with np.load(INDEX) as z:
        select = np.flatnonzero(z["split"]=="val")[:8]
        ids = z["ids"][select].tolist()
        check(len(set(ids))==8 and not set(ids)&set(z["ids"][z["split"]=="test"]),"Bad cohort")
        chosen = z["chosen"][select].tolist()
        truth = dict(zip(ids,z["theta"][select].astype(float)))
        ions = dict(zip(ids,z["iota"][select]))
    with np.load(STARTS) as z:
        np.testing.assert_array_equal(z["ids"],ids)
        starts = {(mid,k):np.clip(z[f"theta{k}"][i],1.e-5,1-1.e-5)
                  for k in (1,3) for i,mid in enumerate(ids)}
    cohort = set(starts)
    all_rows = {}
    common = {}
    for method in CASES:
        folder = ROOT/method
        p = json.loads((folder/"protocol.json").read_text(encoding="utf-8"))
        check((p["method"],p["ids"],p["current_indices"],p["steps"])==(method,ids,chosen,500),method)
        check(p["index_sha256"]==sha(INDEX) and p["start_sha256"]==sha(STARTS), "Cohort provenance")
        if method.endswith("diffusion"):
            check(p["modes"]==12 and p["trial_sha256"]==sha(ROOT/"diffusion.py"),"Trial function version")
        if method=="balance_scaled":
            check(p["trial_sha256"]==sha(ROOT/"current_control.py"),"Scaling control version")
        if method in ("balance_scaled","balance_diffusion"):
            check(p["balance_sha256"]==sha(ROOT/"balance.py"),"Weak balance version")
        keys = ("settings","weights","solver_sha256","code_sha256","data","device","torch","dtype","tf32")
        current = {key:p[key] for key in keys}
        check(not common or current==common,"Unmatched training protocol")
        common=current
        weak = method.startswith("balance")
        if weak:
            prefit = load(folder/"prefit.csv")
            check(len(prefit)==16 and {(int(r["material_id"]),int(r["currents"])) for r in prefit}==cohort,
                  "Incomplete initializer")
            for r in prefit:
                mid,k = int(r["material_id"]),int(r["currents"])
                np.testing.assert_array_equal(json.loads(r["current_values"]),ions[mid][:k])
                check(0<int(r["nfev"])<=80 and int(r["status"])>0 and
                      0<=float(r["final"])<=float(r["initial"])+1.e-12,"Bad least-squares result")
        raw = load(folder/"measurements.csv")
        check(len(raw)==32,f"{method} incomplete")
        for r in raw:
            mid,k,stage = int(r["material_id"]),int(r["currents"]),r["stage"]
            key = method,mid,k,stage
            check((mid,k) in cohort and key not in all_rows and stage in ("initial","final"),key)
            check(int(r["steps"])==(500 if stage=="final" else 0),key)
            frames = json.loads(r["valid_frames"])
            check(len(frames)==k and all(2<=n<=151 for n in frames),key)
            for col in (*PROPERTIES,*FIELDS,*TIMES,*THETA,"lo","hi"):
                r[col]=float(r[col])
                check(np.isfinite(r[col]) and (col=="lo" or r[col]>=0),key)
            check((r["train_s"]>0)==(stage=="final") and (r["initialization_s"]>0)==weak,key)
            np.testing.assert_allclose(r["total_s"],r["initialization_s"]+r["train_s"],atol=1.e-10,rtol=0)
            verify_curves(r, truth[mid])
            if stage=="initial" and not weak:
                np.testing.assert_allclose([r[x] for x in THETA],starts[mid,k],rtol=0,atol=2.e-7)
            all_rows[key]=r
    for mid,k in cohort:
        base=all_rows["baseline",mid,k,"initial"]
        check(json.loads(base["valid_frames"])[0]==json.loads(all_rows["baseline",mid,1,"initial"]["valid_frames"])[0],
              "Different shared current mask")
        for m in CASES:
            initial,final=(all_rows[m,mid,k,s] for s in ("initial","final"))
            check(initial["initialization_s"]==final["initialization_s"],"Prefit timing mismatch")
            for r in (initial,final):
                check(all(r[x]==base[x] for x in ("lo","hi","valid_frames")),"Unmatched evaluation range")
            ref = all_rows["balance_joint" if m.startswith("balance") else "baseline",mid,k,"initial"]
            np.testing.assert_allclose([initial[x] for x in THETA],[ref[x] for x in THETA],atol=1.e-7,rtol=0)
    return ids,all_rows


def main():
    ids,raw=validate()
    materials,summary,pairs=[],[],[]
    for k in (1,3):
        vectors={}
        for method in METHODS:
            source={"fno":"baseline","weak":"balance_joint"}.get(method,method)
            stage="final" if method in CASES else "initial"
            rows=[raw[source,mid,k,stage] for mid in ids]
            for mid,r in zip(ids,rows):
                rec=dict(currents=k,material_id=mid,method=method,source=source,stage=stage,steps=r["steps"],
                         valid_frames=r["valid_frames"],lo=r["lo"],hi=r["hi"])
                rec.update({key:r[key] if stage=="final" or key not in FIELDS else None
                            for key in (*PROPERTIES,*FIELDS,*TIMES,*THETA)})
                materials.append(rec)
            agg=dict(currents=k,method=method,n_materials=len(ids),steps=rows[0]["steps"],
                     timing="Additional to cached FNO",timing_source=source)
            vectors[method]={}
            for key in (*PROPERTIES,*FIELDS,*TIMES):
                v=np.array([r[key] for r in rows]) if key not in FIELDS or stage=="final" else None
                vectors[method][key]=v
                agg["median_"+key]=np.median(v) if v is not None else None
                agg["mean_"+key]=v.mean() if v is not None else None
                if key in TIMES:
                    agg["sum_"+key]=v.sum()
            summary.append(agg)
        for ref,test in itertools.combinations(METHODS,2):
            pair=dict(currents=k,reference=ref,candidate=test,n_materials=len(ids))
            for key in (*PROPERTIES,*FIELDS,"total_s"):
                a,b=vectors[ref][key],vectors[test][key]
                delta=None if a is None or b is None else b-a
                pair[key+"_wins"]=None if delta is None else np.count_nonzero(delta<0)
                pair[key+"_ties"]=None if delta is None else np.count_nonzero(delta==0)
                pair[key+"_median_delta"]=None if delta is None else np.median(delta)
            both=np.column_stack([vectors[test][key] < vectors[ref][key] for key in PROPERTIES[:2]])
            pair["both_D_t_wins"]=np.count_nonzero(both.all(axis=1))
            pairs.append(pair)
    save("aggregate.csv",summary)
    save("per_material.csv",materials)
    save("paired.csv",pairs)
    print(f"Validated {len(raw)} initial/final rows. Wrote {len(summary)} summaries, "
          f"{len(materials)} material estimates and {len(pairs)} paired comparisons.")
    for r in summary:
        print(r["currents"],r["method"],*[f"{r['median_'+x]:.6g}" if r["median_"+x] is not None else "-"
              for x in (*PROPERTIES[:2],*FIELDS[:2],*TIMES)])


if __name__=="__main__":
    main()
