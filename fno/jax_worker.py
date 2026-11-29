"""Differentiable-solver refinement with the repo's JAX solver (solver/integrate.py: Crank-Nicolson + Newton,
implicit-function-theorem adjoint gradients). Same data, start and L-BFGS-B settings as solver_worker.py
(Junbo's Numba solver) so that only the solver differs."""
import os
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
import sys, json, time, numpy as np
REPO = os.environ.get('DIFFION_REPO', os.path.expanduser('~/diffion'))
sys.path.insert(0, REPO)
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from scipy.optimize import minimize
from solver.integrate import simulate, Protocol, SolverOptions
from solver.fv import uniform_grid
from solver.properties import BernsteinMaterial, RHO_COEFF

N_CELLS, STEPS = 580, 16            # 2 cells per 290-grid bin (as Junbo's), 16 Crank-Nicolson steps per frame interval
MODEL = BernsteinMaterial(jnp.asarray(RHO_COEFF))
GRID = uniform_grid(N_CELLS)

def make(tau, y, iota):
    """jit-compiled value_and_grad of the binned-c MSE (identical loss to solver_worker.objective)."""
    def loss(th):
        c, info = simulate(th, Protocol(model=MODEL, c0=jnp.ones(N_CELLS), t_obs=jnp.asarray(tau), iota=iota),
                           GRID, SolverOptions(steps_per_interval=STEPS))
        cb = c.reshape(len(tau), y.shape[1], N_CELLS // y.shape[1]).mean(-1)
        return jnp.mean((cb - y) ** 2), info['newton_converged']
    return jax.jit(jax.value_and_grad(loss, has_aux=True))

def truth_rmse(row, data_file):
    z = np.load(data_file); m = z['mask'][row, 0]
    f = make(z['tau'][row, 0][m], z['c'][row, 0][m].astype(float), float(z['iota'][row, 0]))
    (v, _), _ = f(jnp.asarray(z['theta'][row], dtype=jnp.float64)); return float(np.sqrt(v))

def fit(task):
    row, data_file, start_file, out_dir = task
    dest = os.path.join(out_dir, f'{row:03d}.json')
    if os.path.exists(dest): return
    z = np.load(data_file); s = np.load(start_file)
    m = z['mask'][row, 0]; tau = z['tau'][row, 0][m]; y = z['c'][row, 0][m].astype(float); io = float(z['iota'][row, 0])
    th0 = np.clip(s['theta'][row].astype(float), 1e-6, 1-1e-6)
    t = time.perf_counter(); f = make(tau, y, io); f(jnp.asarray(th0)); compile_s = time.perf_counter() - t
    best = [np.inf, th0.copy()]
    def loss(th):
        (v, ok), g = f(jnp.asarray(th)); v = float(v); g = np.asarray(g, dtype=float)
        if not (bool(ok) and np.isfinite(v) and np.isfinite(g).all()): return 1e8, np.zeros(8)
        if v < best[0]: best[:] = [v, th.copy()]
        return v*1e8, g*1e8
    t = time.perf_counter()
    r = minimize(loss, th0, method='L-BFGS-B', jac=True, bounds=[(0., 1.)]*8,
                 options=dict(maxiter=150, maxfun=220, ftol=1e-11, gtol=1e-5, maxls=20))
    el = time.perf_counter() - t
    os.makedirs(out_dir, exist_ok=True)
    json.dump(dict(row=row, id=int(z['ids'][row]), theta=best[1].tolist(), c_rmse=float(np.sqrt(best[0])),
                   evals=int(r.nfev), elapsed_s=el, compile_s=compile_s, status=str(r.message)), open(dest + '.tmp', 'w'))
    os.replace(dest + '.tmp', dest)
