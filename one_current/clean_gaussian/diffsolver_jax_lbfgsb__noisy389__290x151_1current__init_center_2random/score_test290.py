"""Score the differentiable-solver fits exactly like step1_eval_nets.py (Junbo's 290x151 one-current test).

D: relative L2 error [%] of D(c) (up to a constant factor) on 301 points of u over the clean observed range;
t+0: RMSE on the same points.  Rows: test = gaussian_noisy (the 344 with clean data,
clean observed range as window) and gaussian_noisy_all389 (noisy observed range as window).
Also writes diffsolver_per_material.csv (one row per material).  Columns are the same as step1_net_scores_290x151_1current.csv.
"""
import os, json, glob, numpy as np, pandas as pd

U = os.environ.get("DIFFION_FINAL_P", os.path.expanduser("~/Desktop/Final_P")) + "/"

def curves(theta, lo, hi, n=301):
    u = np.linspace(np.maximum(lo, 0)/2, np.minimum(hi, 2)/2, n, axis=1)
    b = np.stack(((1-u)**3, 3*u*(1-u)**2, 3*u**2*(1-u), u**3), axis=2)
    d = np.exp(np.log(20)*np.einsum('ntk,nk->nt', b, theta[:, :4]))   # D up to a constant factor
    t = -.25 + 1.25*np.einsum('ntk,nk->nt', b, theta[:, 4:])
    return d, t

def errors(est, truth, lo, hi):
    d, t = curves(est, lo, hi); dt, tt = curves(truth, lo, hi)
    return 100*np.linalg.norm(d-dt, axis=1)/np.linalg.norm(dt, axis=1), np.sqrt(np.mean((t-tt)**2, axis=1))

cl = dict(np.load(U + "Synthetic data noised/claude_test290/test290_1cur_clean.npz"))
za = dict(np.load(U + "diffsolver_test290/test290_1cur_gaussian_noisy_v2.npz"))
lo = np.nanmin(cl['c'], axis=(1, 2, 3)); hi = np.nanmax(cl['c'], axis=(1, 2, 3))
lo_a = np.nanmin(za['c'], axis=(1, 2, 3)); hi_a = np.nanmax(za['c'], axis=(1, 2, 3))

def load(kind, ids):
    got = {}
    for f in glob.glob(f"runs/{kind}_*.json"):
        d = json.load(open(f)); got[d['id']] = d
    have = np.array([i in got for i in ids])
    est = np.array([got[i]['theta'] if i in got else np.full(8, np.nan) for i in ids])
    wall = np.array([got[i]['wall_s'] if i in got else np.nan for i in ids])
    return est, have, wall

rows = []
common = np.isin(za['ids'], cl['ids'])
for test, kind, ids, truth, l, h in (("gaussian_noisy", "noisy", cl['ids'], cl['theta'], lo, hi),
                                       ("gaussian_noisy_all389", "noisy", za['ids'], za['theta'], lo_a, hi_a)):
    est, have, wall = load(kind, list(ids))
    de, te = errors(est[have], truth[have], l[have], h[have])
    rows.append(dict(train="-", arch="diff_solver", seed=0, test=test, D_mean_pct=de.mean(), D_median_pct=np.median(de),
                     t_mean_rmse=te.mean(), t_median_rmse=np.median(te), n=int(have.sum()),
                     n_expected=len(ids), wall_s_per_material=np.nanmean(wall)))
df = pd.DataFrame(rows)
# per-material table (all 389, noisy observed range as window)
recs = {json.load(open(f))['id']: json.load(open(f)) for f in glob.glob("runs/noisy_*.json")}
est = np.array([recs[int(i)]['theta'] for i in za['ids']])
de, te = errors(est, za['theta'], lo_a, hi_a)
pm = pd.DataFrame({"id": za['ids'], "iota": za['iota'][:, 0]})
for k in range(8): pm[f"theta_fit_{k}"] = est[:, k]
for k in range(8): pm[f"theta_true_{k}"] = za['theta'][:, k]
pm["D_err_pct"], pm["t_rmse"] = de, te
for key in ("rmse_mM", "nfev", "frames", "wall_s"): pm[key] = [recs[int(i)][key] for i in za['ids']]
pm.to_csv("diffsolver_per_material.csv", index=False)
df.to_csv("diffsolver_scores_290x151_1current.csv", index=False)
print(df.round(4).to_string(index=False))
