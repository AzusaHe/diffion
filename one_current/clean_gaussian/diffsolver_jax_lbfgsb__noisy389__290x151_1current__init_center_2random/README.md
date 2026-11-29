# Differentiable solver (JAX, L-BFGS-B) on the 389 noisy test materials — 290×151, one current

Folder name: `diffsolver_jax_lbfgsb` (method) · `noisy389` (test set) · `290x151_1current` (grid, currents) · `init_center_2random`
(starts: all 0.5 + two random, best kept).

JAX differentiable solver (diffion stage-2 model) fitted to each of the 389 noisy test materials; scored exactly like
`step1_eval_nets.py` so the rows line up with `step1_net_scores_290x151_1current.csv` (FNO / Conv-MLP).

## Results

| test | n | D error mean (%) | D error median (%) | $t_+^0$ RMSE mean | $t_+^0$ RMSE median |
|---|---|---|---|---|---|
| gaussian_noisy (344 with clean data) | 344 | 0.57 | 0.32 | 0.0045 | 0.0020 |
| gaussian_noisy_all389 | 389 | 0.58 | 0.34 | 0.0045 | 0.0020 |

Concentration misfit 2.19–2.71 mM per material (noise 2.24 mM), 53 s mean per material on one CPU core (5.7 core-hours).
The five largest D errors (4–7 %) are high-current materials with 2–6 valid frames.

## Setup

- Data: `test290_1cur_gaussian_noisy_v2.npz`, Junbo's 389 test ids, same current / valid mask / tau / theta as his file;
  Gaussian noise 2.2 mM at 2.97 M added at 290 bins (`290_151_noised`, seed `[20261124, 290, id]`). Not in git — rebuild with
  `make_test290_noisy_v2.py`.
- Forward model: the repo's `solver/` package (diffion stage 2) with the generator's density (`RHO_COEFF`), scales and bounds; uniform 290-cell
  grid, $c(x,0)=1$, Crank–Nicolson (4 steps per 240 s frame, 4 Rannacher half steps), Newton with O(N) structured solve,
  implicit-function-theorem gradients, float64 on CPU.
- Fit: 8 Bernstein coefficients $\theta\in[0,1]^8$ by scipy L-BFGS-B on `jax.value_and_grad` of the concentration MSE over the
  valid frames; 3 starts (all 0.5, two uniform[0.2, 0.8] with seed 0), best kept.
- Scoring: `errors()` copied from `step1_eval_nets.py` — relative L2 error of $D(c)$ (up to a constant) and RMSE of $t_+^0(c)$ on
  301 points over the clean observed range (344 rows) or the noisy observed range (all 389).

## Reproduce

```
python make_test290_noisy_v2.py                 # from Final_P
python fit_test290.py noisy runs [start end]    # resumable, one JSON per material
python score_test290.py                         # -> diffsolver_scores_290x151_1current.csv, diffsolver_per_material.csv
```
Run from this folder. The scripts import `solver/` from the repo root and read the data from `$DIFFION_FINAL_P`
(default `~/Desktop/Final_P`). `fit_test290.py` writes one JSON per material to `runs/` (not committed; merged into
`diffsolver_per_material.csv`).

Not done here: clean-data fits, starts from the FNO-clean predictions, and NM / CMA-ES / BO on this test set.
