"""Fit eight transport coefficients to post-initial experimental CP scans at their measured sites."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time
import warnings

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import numpy as np
from scipy.optimize import minimize
from .experimental290_forward import (
    BINS, CONCENTRATION_M, INPUTS, RESULTS, atomic_json, load_experiment, midpoint_prediction, score_theta, validate_theta)


@lru_cache(maxsize=1)
def jax_function():
    import jax
    import jax.numpy as jnp
    from solver import BernsteinMaterial, Protocol, RHO_COEFF, SolverOptions, simulate, uniform_grid

    grid = uniform_grid(2*BINS)
    opts = SolverOptions(domain_c_min=-np.inf, domain_c_max=np.inf)
    material = BernsteinMaterial(jnp.asarray(RHO_COEFF))

    def loss(theta, initial, current, times, left, frac, observed, mask):
        protocol = Protocol(material, jnp.repeat(initial,2), times, current)
        simulated, info = simulate(theta, protocol, grid, opts)
        bins = simulated.reshape((len(times), BINS, 2)).mean(axis=-1)
        predicted = (1-frac)*bins[:, left] + frac*bins[:, left+1]
        squared = jnp.where(mask, (predicted-observed)**2, 0)
        return squared.sum()/mask.sum(), jnp.all(info["valid_obs"])
    return jax.jit(jax.value_and_grad(loss,has_aux=True))


def jax_fit(case, theta0):
    import jax.numpy as jnp
    function = jax_function()
    args = tuple(jnp.asarray(item) for item in
                 (case.initial, case.current, case.tau, case.left, case.fraction,
                  np.where(case.finite, case.observed, 0.), case.finite))
    setup = time.perf_counter()
    function.lower(jnp.asarray(theta0), *args).compile()
    compile_s = time.perf_counter()-setup
    scale = (1.e-4 * float(case.observed[case.finite].mean()))**2
    calls = invalid = 0
    initial_mse = None
    best_mse, best_theta = np.inf, None
    clock = time.perf_counter()
    class WallLimit(Exception):
        pass
    def objective(theta):
        nonlocal calls, invalid, initial_mse, best_mse, best_theta
        if calls and time.perf_counter()-clock >= 600:
            raise WallLimit
        (value, ok), derivative = function(jnp.asarray(theta), *args)
        mse, gradient = float(value), np.asarray(derivative)
        calls += 1
        if bool(ok) and np.isfinite(mse) and np.isfinite(gradient).all():
            if calls==1:
                initial_mse=mse
            if mse < best_mse:
                best_mse,best_theta=mse,theta.copy()
            return mse/scale,gradient/scale
        invalid += 1
        return 1.e6/scale,np.zeros_like(theta)
    try:
        fit=minimize(objective,theta0,method="L-BFGS-B",jac=True,bounds=[(0.,1.)]*8,
                     options=dict(maxiter=500,maxfun=2000,ftol=1.e-12,gtol=1.e-9,maxcor=20))
        status=str(fit.message)
        nit=int(fit.nit)
    except WallLimit:
        status="wall_capped"
        nit=None
    elapsed=time.perf_counter()-clock
    if best_theta is None or initial_mse is None:
        raise RuntimeError(f"No valid complete JAX trajectory for {case.case_id}")
    return dict(theta=best_theta.tolist(), initial_rmse_m=CONCENTRATION_M*np.sqrt(initial_mse),
                optimizer_rmse_m=CONCENTRATION_M*np.sqrt(best_mse), time_s=elapsed, calls=calls, iterations=nit,
                invalid_evals=invalid, stop_reason=status, compile_s=compile_s, max_wall_s=600,
                max_iterations=500, max_calls=2000, discretization="Crank–Nicolson, 16 substeps per observed interval, four Rannacher half-steps")


def derivative_free(case,theta0,method,seed):
    from inverse.baselines import Recorder, _EndRun, OPTIMIZERS
    import cma, skopt
    # Exclude imports and JIT compilation from fit timing as in the synthetic benchmark.
    setup=time.perf_counter()
    score_theta(case.case_id,theta0)
    compile_s=time.perf_counter()-setup
    budget=35 if method=="bo" else 500
    def loss(theta):
        prediction=midpoint_prediction(case,theta)
        if not np.isfinite(prediction).all():
            return 1.e6
        return float(np.sqrt(np.square(prediction[case.finite]-case.observed[case.finite]).mean()))
    clock=time.perf_counter()
    rec=Recorder(loss,1.e-4,budget,300.,lambda value:value)
    try:
        if method=="cmaes":
            rec(theta0)
        OPTIMIZERS[method.upper()](rec,theta0,seed,budget-1 if method=="cmaes" else budget)
    except _EndRun:
        pass
    elapsed=time.perf_counter()-clock
    rows=np.asarray(rec.rows)
    best=np.argmin(rows[:,3])
    if not len(rows) or rows[0,3]>=1.e6 or not np.array_equal(rows[0,5:],theta0):
        raise ValueError(f"Invalid starting objective for {case.case_id}/{method}")
    return dict(theta=rows[best,5:].tolist(), initial_rmse_m=CONCENTRATION_M*rows[0,3],
                optimizer_rmse_m=CONCENTRATION_M*rows[best,3], time_s=elapsed, calls=len(rows),
                invalid_evals=int(np.count_nonzero(rows[:,3]>=1.e6)), stop_reason=rec.status(), compile_s=compile_s,
                solver_s=rec.solver_s, max_wall_s=300, max_calls=budget,
                target_rmse_m=CONCENTRATION_M*1.e-4, discretization="linearly implicit midpoint with 580 simulation cells")


def fit_case(case_id,start,method):
    case=load_experiment(case_id)
    theta0=(np.full(8,.5) if start=="center" else
            validate_theta(json.loads((RESULTS/"fno_starts.json").read_text(encoding="utf-8"))[case_id]))
    path=RESULTS/"numerical"/f"{case_id}__{method}__{start}.json"
    signature=hashlib.sha256(Path(__file__).read_bytes()+(Path(__file__).parent/"experimental290_forward.py").read_bytes()).hexdigest()
    if path.exists():
        old=json.loads(path.read_text(encoding="utf-8"))
        if old["input_sha256"]==case.signature and old["theta0"]==theta0.tolist() and old["code_sha256"]==signature:
            print(f"Resumed {case_id} {method} {start}",flush=True)
            return
    print(f"Fitting {case_id} {method} {start}",flush=True)
    stable_seed=int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:4],"little") % (2**31-2)
    result=jax_fit(case,theta0) if method=="jax" else derivative_free(case,theta0,method,stable_seed)
    result.update(case_id=case_id,start=start,method=method,theta0=theta0.tolist(),input_sha256=case.signature,
                  code_sha256=signature,seed=stable_seed if method in ("bo","cmaes") else None,
                  n_measured=int(case.finite.sum()),positive_scans=len(case.tau),
                  fit_rmse_m=result["optimizer_rmse_m"])
    atomic_json(path,result)
    print(f"Done {case_id} {method} {start}: {result['fit_rmse_m']:.5g} M, {result['calls']} calls, {result['time_s']:.1f} s",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases",nargs="+",default=[p.stem for p in sorted(INPUTS.glob("*.npz"))])
    parser.add_argument("--starts",nargs="+",choices=("center","fno"),default=["fno"])
    parser.add_argument("--methods",nargs="+",choices=("jax","nm","bo","cmaes"),required=True)
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    jobs=[(case,start,method) for start in args.starts for case in args.cases for method in args.methods]
    if not jobs:
        raise ValueError("No experimental trajectories are available")
    if args.workers==1:
        for job in jobs: fit_case(*job)
    else:
        # CMA-ES uses process-global RNG; retain its reproducible serial path.
        if "cmaes" in args.methods:
            raise ValueError("Use --workers 1 for reproducible CMA-ES")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending=[pool.submit(fit_case,*job) for job in jobs]
            for future in as_completed(pending): future.result()


if __name__=="__main__":
    main()
