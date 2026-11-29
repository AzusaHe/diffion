"""Rebuild test290_1cur_gaussian_noisy_v2.npz (not in git: 30 MB) from Final_P/290_151_noised.

Takes Junbo's 389 test materials and, for each, the same single current, valid-time mask, tau and theta as
Synthetic data noised/claude_test290/test290_1cur_gaussian_noisy.npz; only the noise is new (2.2 mM at 2.97 M,
added at 290 bins, seed [20261124, 290, id] from noise/noising.py).

    python make_test290_noisy_v2.py   # run from Final_P
"""
import glob, os, numpy as np
old = np.load('Synthetic data noised/claude_test290/test290_1cur_gaussian_noisy.npz')   # ids / current / mask reference
files = {int(os.path.basename(f)[9:15]): f for f in glob.glob('290_151_noised/*/samples/*.npz')}
C, M, TAU, IO, TH = [], [], [], [], []
for n, i in enumerate(old['ids']):
    d = np.load(files[int(i)])
    k = int(np.argmin(np.abs(d['iota'] - old['iota'][n, 0])))
    m = d['valid_time_mask'][k]
    assert abs(d['iota'][k] - old['iota'][n, 0]) < 1e-9 and np.array_equal(m, old['mask'][n, 0])
    C.append(d['concentration_nd'][k][None]); M.append(m[None]); TAU.append(np.where(m, d['tau'], 0)[None])
    IO.append([d['iota'][k]]); TH.append(np.r_[d['D_coefficients_01'], d['t_plus_coefficients_01']])
os.makedirs('diffsolver_test290', exist_ok=True)
np.savez_compressed('diffsolver_test290/test290_1cur_gaussian_noisy_v2.npz', c=np.array(C, np.float32), mask=np.array(M),
                    tau=np.array(TAU), iota=np.array(IO), theta=np.array(TH), ids=old['ids'])
