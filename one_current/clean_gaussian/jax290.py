"""Run main's implicit-adjoint JAX inverse solver on the benchmark's 290 x 151 observations.

From the repository root: python -m one_current.clean_gaussian.jax290 --workers 8
Checkpoints are resumed only with matching observations, initializer and solver code.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import jax
import jax.numpy as jnp
import numpy as np
import scipy
from scipy.optimize import minimize

from solver import BernsteinMaterial, Protocol, RHO_COEFF, SolverOptions, simulate, uniform_grid
from .prepare import CACHE, DATA, HERE, paths

OUT = HERE / "jax290_results"
CHECKPOINTS = CACHE / "jax290" / "fits"
CELLS = 580
BUCKETS = (8, 16, 32, 48, 64, 80, 96, 112, 128, 150)
DOMAINS = ("clean", "gaussian_noisy")
COUNTS = (1, 3)
STARTS = ("center", "fno")
SOURCE = {"clean": "clean", "gaussian_noisy": "Corrected_noisy_data/290_151_noised"}
OPTIONS = SolverOptions(domain_c_min=-np.inf, domain_c_max=np.inf)
MAX_WALL = 600.0
MAX_ITER = 500
PARENT_COMMIT = "f913695"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_file(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w",encoding="utf-8",newline="") as f:
        f.write(text)
    temp.replace(path)


def write_json(path, value):
    write_file(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_file(path, buf.getvalue())


@jax.jit
def current_gradient(theta, current, times, observed, valid):
    """Squared-error sum and gradient for one current's positive-time frames."""
    grid = uniform_grid(CELLS)
    material = BernsteinMaterial(jnp.asarray(RHO_COEFF))
    protocol = Protocol(material, jnp.ones(CELLS), times, current)

    def squared_error(coefficients):
        c, info = simulate(coefficients, protocol, grid, OPTIONS)
        predicted = c.reshape(times.shape[0], 290, 2).mean(-1)
        delta = jnp.where(valid[:, None], predicted - observed, 0.)
        return jnp.sum(delta ** 2), jnp.all(jnp.where(valid, info["valid_obs"], True))

    return jax.value_and_grad(squared_error, has_aux=True)(theta)


def compile_shapes(lengths):
    zero = jnp.zeros
    for k in sorted(lengths):
        current_gradient.lower(zero(8), zero(()), zero(k), zero((k, 290)), zero(k, dtype=bool)).compile()


def bucket(n):
    return next(k for k in BUCKETS if k >= n)


class Inputs:
    def __init__(self):
        index_file = HERE / "corrected_noisy_results/material_index.npz"
        with np.load(index_file) as z:
            test = np.flatnonzero(z["split"] == "test")
            self.ids, self.chosen, self.truth, self.iota = [z[k][test[:300]] for k in ("ids", "chosen", "theta", "iota")]
            test_ids = z["ids"][test]
        assert len(test_ids) == 389 and len(np.unique(self.ids)) == 300
        with np.load(HERE / "fine_df_results/cohort.npz") as z:
            for key, v in (("ids", self.ids), ("current_indices", self.chosen), ("theta_true", self.truth), ("iota", self.iota)):
                np.testing.assert_array_equal(z[key], v)
        self.files = {d: paths(SOURCE[d]) for d in DOMAINS}
        self.starts, self.model_meta = {}, {}
        for domain in DOMAINS:
            for count in COUNTS:
                folder = HERE / ("grid290_results" if domain == "clean" else "corrected_noisy_results/grid290")
                stem = folder / "seed0" / f"{domain}__{count}__fno"
                meta = json.loads(stem.with_suffix(".json").read_text())
                assert (meta["domain"],meta["architecture"],meta["seed"],meta["n_test"],meta["currents"]) == (domain,"fno",0,389,count)
                if domain == "gaussian_noisy":
                    assert meta["dataset_revision"] == "corrected_grid_native_v1" and meta["source_folder"] == SOURCE[domain]
                raw = stem.with_suffix(".npz").read_bytes()
                with np.load(io.BytesIO(raw)) as z:
                    np.testing.assert_array_equal(z["ids"], test_ids)
                    theta, lo, hi = (z[k][:300].astype(np.float64) for k in ("theta","lo","hi"))
                assert theta.shape == (300,8) and np.isfinite(theta).all() and np.all((theta>=0)&(theta<=1))
                self.starts[domain,count] = theta,lo,hi
                self.model_meta[domain,count] = dict(predictions_path=stem.with_suffix(".npz").relative_to(HERE).as_posix(),
                                                     predictions_sha256=digest(raw), mean_FNO_inference_s=meta["test_s"]/389)
        srcdir = HERE.parents[1] / "solver"
        implementation = {p.name:digest(p.read_bytes()) for p in (srcdir / name for name in
                          ("__init__.py","integrate.py","properties.py","fv.py","structured.py"))}
        self.protocol = dict(main_commit=PARENT_COMMIT, implementation_sha256=implementation,
            material_index_sha256=digest(index_file.read_bytes()), observation_grid=[290,151], solver_cells=CELLS,
            n_materials=300,currents=list(COUNTS),starts=list(STARTS),domains=SOURCE,
            finite_volume="Main Crank-Nicolson, implicit Newton solve and implicit-function JAX adjoint. Average adjacent simulated cells.",
            steps_per_positive_time_interval=OPTIONS.steps_per_interval,rannacher_half_steps=OPTIONS.rannacher,
            newton_atol=OPTIONS.newton_atol,newton_rtol=OPTIONS.newton_rtol,max_newton=OPTIONS.max_newton,
            optimizer="scipy L-BFGS-B",maxiter=MAX_ITER,maxfun=4*MAX_ITER,max_wall_s=MAX_WALL,maxcor=20,ftol=1e-12,gtol=1e-9,
            parameter_box=[0.,1.],objective="Concentration MSE across all valid input cells and frames (including t=0); divided by (1e-4 mean observed c)^2 for optimization.",
            timing="Worker wall seconds inside a fit; JIT, data preparation, prior training/inference and scoring are excluded. One evaluation includes both forward and adjoint passes across the selected currents.",
            initialization={f"{d}__{c}":v for (d,c),v in self.model_meta.items()}, jax=jax.__version__,scipy=scipy.__version__,
            device=str(jax.devices()[0]),x64=bool(jax.config.jax_enable_x64))
        self.signature=digest(json.dumps(self.protocol,sort_keys=True).encode())

    @lru_cache(maxsize=12)
    def load(self, row, domain):
        mid=int(self.ids[row])
        raw=self.files[domain][mid].read_bytes()
        with np.load(io.BytesIO(raw)) as z:
            js=self.chosen[row]
            assert int(z["material_sample_id"])==mid
            np.testing.assert_array_equal(self.truth[row], np.r_[z["D_coefficients_01"],z["t_plus_coefficients_01"]])
            np.testing.assert_array_equal(z["iota"][js],self.iota[row])
            if domain=="gaussian_noisy":
                np.testing.assert_array_equal(z["noise_seed"], [20261124,290,mid])
            mask=z["valid_time_mask"][js].astype(bool)
            times=z["tau"].astype(float)
            y=z["concentration_nd"][js]
            if domain=="clean":
                assert y.shape==(3,151,1160)
                y=y.reshape(3,151,290,4).mean(-1,dtype=np.float64)
            else:
                assert y.shape==(3,151,290)
                y=y.astype(np.float64)
        assert times[0]==0 and np.all(np.diff(times)>0) and np.all(mask[:,0])
        assert np.array_equal(mask,np.arange(151)[None,:]<mask.sum(1)[:,None]) and np.isfinite(y[mask]).all()
        return y,mask,times,digest(raw)


class Observations:
    def __init__(self, state, row, domain, count):
        y, mask, times, self.source_sha = state.load(row, domain)
        y, mask = y[:count],mask[:count]
        observed=y[mask]
        self.lo,self.hi=float(observed.min()),float(observed.max())
        self.mean=float(observed.mean())
        self.zero_error=float(np.sum((1-y[:,0])**2))
        self.n=observed.size
        self.valid_frames=mask.sum(1).tolist()
        self.trajectories=[]
        for j,frames in enumerate(self.valid_frames):
            n=frames-1
            if n==0:
                continue
            size=bucket(n)
            # Zero-duration trailing steps keep each solve at its own final observed
            # state. Bucketing shares compiled shapes without skipping observations.
            t=np.pad(times[1:frames],(0,size-n),mode="edge")
            values=np.pad(y[j,1:frames],((0,size-n),(0,0)),mode="constant")
            self.trajectories.append(tuple(jnp.asarray(a) for a in
                (state.iota[row,j],t,values,np.arange(size)<n)))
        _,lo,hi=state.starts[domain,count]
        np.testing.assert_allclose([self.lo,self.hi],[lo[row],hi[row]],rtol=1.e-6,atol=1.e-7)

    def gradient(self,theta):
        jobs=[current_gradient(jnp.asarray(theta),*args) for args in self.trajectories]
        sse,gradient,valid=self.zero_error,np.zeros(8),True
        for (value,ok),derivative in jobs:
            sse+=float(value)
            gradient+=np.asarray(derivative)
            valid=valid and bool(ok)
        return sse/self.n,gradient/self.n,valid and np.isfinite(sse) and np.isfinite(gradient).all()


def curve_errors(theta, truth, lo, hi):
    u=np.linspace(max(0.,lo),min(2.,hi),301)/2
    basis=np.array([(1-u)**3,3*u*(1-u)**2,3*u*u*(1-u),u**3]).T
    d=np.exp(np.log(20)*(basis@theta[:4]))
    true_d=np.exp(np.log(20)*(basis@truth[:4]))
    return float(100*np.linalg.norm(d-true_d)/np.linalg.norm(true_d)),float(np.sqrt(np.mean((1.25*(basis@(theta[4:]-truth[4:])))**2)))


def fit(state,row,domain,count,start):
    mid=int(state.ids[row])
    path=CHECKPOINTS/f"{domain}__{count}__{start}"/f"{mid:06d}.json"
    problem=Observations(state,row,domain,count)
    if path.exists():
        record=json.loads(path.read_text(encoding="utf-8"))
        if record["protocol_sha256"]==state.signature and record["sample_sha256"]==problem.source_sha:
            return record
    theta0=np.full(8,.5) if start=="center" else state.starts[domain,count][0][row].copy()
    assert sum(problem.valid_frames)>count
    scale=(1.e-4*problem.mean)**2
    best_theta,best_mse=theta0.copy(),float("inf")
    log=[]
    tick=time.perf_counter()
    class WallLimit(Exception):
        pass
    def objective(th):
        nonlocal best_theta,best_mse
        if log and time.perf_counter()-tick>MAX_WALL:
            raise WallLimit
        mse,g,ok=problem.gradient(np.clip(th,0,1))
        if ok:
            if mse<best_mse:
                best_theta,best_mse=th.copy(),mse
        else:
            mse,g=1.,np.zeros(8)
        log.append([time.perf_counter()-tick,float(np.sqrt(mse)),bool(ok)])
        return mse/scale,g/scale
    try:
        res=minimize(objective,theta0,jac=True,method="L-BFGS-B",bounds=[(0.,1.)]*8,
            options=dict(maxiter=MAX_ITER,maxfun=4*MAX_ITER,ftol=1.e-12,gtol=1.e-9,maxcor=20))
        status="converged" if res.success else str(res.message)
        iterations=int(res.nit)
    except WallLimit:
        status="wall_capped"
        iterations=None
    elapsed=time.perf_counter()-tick
    nvalid=sum(e[-1] for e in log)
    if not nvalid:
        status="no_valid_evaluation"
    id_error,it_error=curve_errors(theta0,state.truth[row],problem.lo,problem.hi)
    d_error,t_error=curve_errors(best_theta,state.truth[row],problem.lo,problem.hi)
    record=dict(domain=domain,currents=count,start=start,material_id=mid,
        D_pct=d_error,t_rmse=t_error,initial_D_pct=id_error,initial_t_rmse=it_error,
        c_rmse=float(np.sqrt(best_mse)) if nvalid else None,initial_c_rmse=log[0][1] if log[0][-1] else None,
        fit_s=elapsed,evaluations=len(log),iterations=iterations,status=status,invalid_evaluations=len(log)-nvalid,
        observed_c_min=problem.lo,observed_c_max=problem.hi,valid_frames=problem.valid_frames,
        current_indices=state.chosen[row,:count].tolist(),theta=best_theta.tolist(),theta0=theta0.tolist(),
        protocol_sha256=state.signature,sample_sha256=problem.source_sha,log=log)
    write_json(path,record)
    return record


def publish(state):
    material_rows=[]
    summary=[]
    for domain in DOMAINS:
        for count in COUNTS:
            for start in STARTS:
                files=CHECKPOINTS/f"{domain}__{count}__{start}"
                records=[json.loads(p.read_text(encoding="utf-8")) for p in sorted(files.glob("*.json"))]
                if len(records)!=300:
                    continue
                assert all(r["protocol_sha256"]==state.signature for r in records)
                assert set(r["material_id"] for r in records)==set(state.ids)
                for r in records:
                    material_rows.append({k:json.dumps(v,separators=(",",":")) if isinstance(v,list) else v
                                          for k,v in r.items() if k!="log"})
                def median(k):
                    vals=[r[k] for r in records if r[k] is not None]
                    return float(np.median(vals)) if vals else None
                summary.append(dict(domain=domain,currents=count,start=start,n_test=len(records),
                    initial_D_median_pct=median("initial_D_pct"),D_median_pct=median("D_pct"),
                    initial_t_median_rmse=median("initial_t_rmse"),t_median_rmse=median("t_rmse"),
                    median_c_rmse=median("c_rmse"),median_evaluations=median("evaluations"),
                    median_fit_s=median("fit_s"),mean_fit_s=float(np.mean([r["fit_s"] for r in records])),
                    converged=sum(r["status"]=="converged" for r in records),wall_capped=sum(r["status"]=="wall_capped" for r in records),
                    no_valid_evaluation=sum(r["status"]=="no_valid_evaluation" for r in records),
                    mean_FNO_inference_s=state.model_meta[domain,count]["mean_FNO_inference_s"] if start=="fno" else 0.))
    if summary:
        write_csv(OUT/"materials.csv",material_rows)
        write_csv(OUT/"summary.csv",summary)
        manifest=dict(main_commit=PARENT_COMMIT,protocol_sha256=state.signature,
                      summary_sha256=digest((OUT/"summary.csv").read_bytes()),
                      materials_sha256=digest((OUT/"materials.csv").read_bytes()),
                      expected_conditions=8,completed_conditions=len(summary),
                      completed_fits=len(material_rows),complete=len(summary)==8)
        write_json(OUT/"completion_manifest.json",manifest)
    return len(summary)


def validate(state):
    p=Observations(state,0,"clean",1)
    th=np.full(8,.5)
    truth=state.truth[0]
    m_true,_,ok=p.gradient(truth)
    assert ok
    m,g,ok=p.gradient(th)
    assert ok
    # Direction with four D coefficients and four transference coefficients.
    direction=np.arange(1.,9.)*np.array([1,-1,-1,1,1,1,-1,-1])
    direction/=np.linalg.norm(direction)
    h=1.e-5
    plus,_,okp=p.gradient(th+h*direction)
    minus,_,okm=p.gradient(th-h*direction)
    assert okp and okm
    numeric=(plus-minus)/(2*h)
    np.testing.assert_allclose(g@direction,numeric,rtol=1.e-5,atol=2.e-9)
    checks=dict(material_id=int(state.ids[0]),currents=1,clean_truth_c_rmse=float(np.sqrt(m_true)),clean_center_c_rmse=float(np.sqrt(m)),
                adjoint_directional_derivative=float(g@direction),central_difference=float(numeric),finite_difference_step=h)
    for domain in DOMAINS:
        p=Observations(state,0,domain,3)
        m,_,ok=p.gradient(truth)
        assert ok
        checks[domain+"_truth_c_rmse_three"]=float(np.sqrt(m))
        checks[domain+"_valid_frames_three"]=p.valid_frames
    write_json(OUT/"validation.json",checks)
    print("Validation",json.dumps(checks),flush=True)


def validate_cohort(state):
    """Fingerprint the 300 files from each domain and check both current selections."""
    fingerprints={d:[] for d in DOMAINS}
    frame_counts={d:[] for d in DOMAINS}
    for row in range(len(state.ids)):
        for domain in DOMAINS:
            y,mask,_,source_hash=state.load(row,domain)
            frame_counts[domain].extend(mask.sum(1).tolist())
            fingerprints[domain].append(bytes.fromhex(source_hash))
            for count in COUNTS:
                observed=y[:count][mask[:count]]
                _,lo,hi=state.starts[domain,count]
                np.testing.assert_allclose([observed.min(),observed.max()],[lo[row],hi[row]],rtol=1.e-6,atol=1.e-7)
                assert mask[:count].sum()>count
    checks={d:dict(materials=len(state.ids),ordered_source_files_sha256=digest(b"".join(fingerprints[d])),
                   valid_frames_min=min(frame_counts[d]),valid_frames_max=max(frame_counts[d])) for d in DOMAINS}
    write_json(OUT/"cohort_validation.json",checks)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--rows",type=int,default=300,choices=range(1,301),metavar="1..300")
    parser.add_argument("--validate",action="store_true")
    parser.add_argument("--publish-only",action="store_true")
    args=parser.parse_args()
    state=Inputs()
    if args.publish_only:
        print("Published",publish(state),"complete conditions")
        return
    write_json(OUT/"protocol.json",state.protocol)
    lengths=set(BUCKETS) if args.rows>4 else {
        bucket(int(k)-1) for row in range(args.rows) for d in DOMAINS for k in state.load(row,d)[1].sum(1) if k>1}
    print("Compiling JAX solver", sorted(lengths),flush=True)
    compile_shapes(lengths)
    if args.validate or not (OUT/"validation.json").exists():
        validate(state)
    if args.validate or not (OUT/"cohort_validation.json").exists():
        validate_cohort(state)
    if args.validate:
        return
    jobs=[(row,d,c,s) for row in range(args.rows) for c in COUNTS for s in STARTS for d in DOMAINS]
    tic=time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        futures={pool.submit(fit,state,*job):job for job in jobs}
        for i,future in enumerate(as_completed(futures),1):
            r=future.result()
            if i<=16 or i%16==0:
                print(f"{i}/{len(jobs)} {r['domain']} {r['currents']} {r['start']} material {r['material_id']}: "
                      f"{r['status']}, {r['evaluations']} evaluations, {r['fit_s']:.1f}s; elapsed {time.perf_counter()-tic:.1f}s",flush=True)
    print("Published",publish(state),"complete conditions",flush=True)


if __name__=="__main__":
    main()
