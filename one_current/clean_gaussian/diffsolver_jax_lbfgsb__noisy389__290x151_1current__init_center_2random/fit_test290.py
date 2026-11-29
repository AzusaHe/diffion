"""Differentiable-solver fits of Junbo's 290x151 one-current test materials, scored like step1_eval_nets.py.

    python fit_test290.py <clean|noisy> <out_dir> [start end]

Forward model = the data generator's: diffion stage-2 material model (cubic-Bernstein D, t+0; RHO_COEFF density),
uniform 290-cell grid, c(x, 0) = 1, one current iota.  theta (8) fitted by L-BFGS-B on jax.value_and_grad of the
concentration MSE over the valid frames; 3 starts, best kept.
"""
import sys, os, json, time, numpy as np, jax, jax.numpy as jnp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))   # repo root: solver/
from scipy.optimize import minimize
import solver
from solver import Protocol, SolverOptions, simulate, uniform_grid, BernsteinMaterial, RHO_COEFF

# data files are not in git; set DIFFION_FINAL_P to the folder that holds them (default: ~/Desktop/Final_P)
U = os.environ.get("DIFFION_FINAL_P", os.path.expanduser("~/Desktop/Final_P")) + "/"
FILES = {"clean": U + "Synthetic data noised/claude_test290/test290_1cur_clean.npz",
         "noisy": U + "diffsolver_test290/test290_1cur_gaussian_noisy_v2.npz"}
grid = uniform_grid(290); model = BernsteinMaterial(jnp.asarray(RHO_COEFF))
opts = SolverOptions(steps_per_interval=4, rannacher=4)
BUCKETS = (4, 8, 16, 32, 64, 151)

def make_loss(K):
    @jax.jit
    def vg(theta, t_obs, iota, c_obs, w):
        def loss(th):
            c, info = simulate(th, Protocol(model, 1.0, t_obs, iota), grid, opts)
            r = (c - c_obs) * w[:, None]
            return jnp.sum(r ** 2) / jnp.sum(w) / c_obs.shape[1], jnp.all(info["valid_obs"] | (w == 0))
        (v, ok), g = jax.value_and_grad(loss, has_aux=True)(theta)
        return v, g, ok
    return vg
VG = {K: make_loss(K) for K in BUCKETS}

def fit_one(c, tau, mask, iota, starts):
    keep = mask & (tau > 0); t = tau[keep]; y = c[keep]; K0 = len(t)
    K = next(b for b in BUCKETS if b >= K0)
    t_pad = np.r_[t, t[-1] + 1e-9 * np.arange(1, K - K0 + 1)]
    y_pad = np.r_[y, np.repeat(y[-1:], K - K0, 0)]; w = np.r_[np.ones(K0), np.zeros(K - K0)]
    args = (jnp.asarray(t_pad), jnp.asarray(iota), jnp.asarray(y_pad, dtype=jnp.float64), jnp.asarray(w))
    nfev = [0]
    def f(th):
        nfev[0] += 1
        v, g, ok = VG[K](jnp.asarray(th), *args)
        v, g = float(v), np.asarray(g)
        if not (np.isfinite(v) and np.all(np.isfinite(g))): return 1.0, np.zeros(8)
        return v, g
    best = None
    for z0 in starts:
        r = minimize(f, z0, jac=True, method="L-BFGS-B", bounds=[(0, 1)] * 8,
                     options=dict(maxiter=300, ftol=1e-15, gtol=1e-11))
        if best is None or r.fun < best.fun: best = r
    return best.x, float(best.fun), nfev[0], K0

if __name__ == "__main__":
    kind, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    z = dict(np.load(FILES[kind]))
    a, b = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, len(z["ids"]))
    rng = np.random.default_rng(0)
    starts = [np.full(8, 0.5), rng.uniform(0.2, 0.8, 8), rng.uniform(0.2, 0.8, 8)]
    for n in range(a, min(b, len(z["ids"]))):
        f_out = f"{out}/{kind}_{int(z['ids'][n]):06d}.json"
        if os.path.exists(f_out): continue
        t0 = time.time()
        th, mse, nf, K0 = fit_one(z["c"][n, 0].astype(np.float64), z["tau"][n, 0], z["mask"][n, 0], float(z["iota"][n, 0]), starts)
        json.dump(dict(id=int(z["ids"][n]), theta=th.tolist(), rmse_mM=float(np.sqrt(mse) * 3000), nfev=nf, frames=int(K0),
                       wall_s=time.time() - t0), open(f_out, "w"))
        print(f"{kind} {n} id {int(z['ids'][n])}: frames {K0}, RMSE {np.sqrt(mse)*3000:.2f} mM, nfev {nf}, "
              f"|theta err| {np.abs(th - z['theta'][n]).max():.3f}, {time.time()-t0:.0f}s", flush=True)
