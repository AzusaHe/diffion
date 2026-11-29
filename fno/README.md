# FNO, TTT and JAX differentiable-solver refinement at 290 × 151 (one current, seed 0)

The eight Bernstein coefficients of $D(c)$ and $t_+^0(c)$ are estimated on 290 × 151 observations with Junbo's supervised FNO
checkpoints (`one_current/clean_gaussian/trained_models/grid_290x151/<domain>/1_current/seed_0/fno`, Junbo branch b61fd67; the
noisy checkpoint is the one retrained on the corrected `290_151_noised` data) and refined in two ways:

| Method | What it does |
|---|---|
| `fno` | supervised checkpoint, no refinement |
| `fno_ttt` | Junbo's `learn.py` `adapt()`: independent weight copy per material, 150 AdamW steps on the concentration-conservation residual; rate chosen on 100 validation materials with `learn.score` → 1e-5 |
| `lbfgs_jax_center` | L-BFGS-B from θ = 0.5 with the repo JAX solver |
| `lbfgs_jax_fno` | L-BFGS-B from the FNO's coefficients with the repo JAX solver |

JAX solver: `solver/integrate.py` (Crank–Nicolson + Newton each step, implicit-function adjoint gradients), 580 cells (2 per bin),
16 steps per frame interval, float64, CPU. L-BFGS-B settings as Junbo's `physics_runs.py` (maxiter 150, maxfun 220, ftol 1e-11, gtol 1e-5,
maxls 20, bounds [0, 1]). Loss: mean squared error of the 290 binned concentrations over the valid frames.
Materials: solver runs use Junbo's cohort, the first 300 test materials (`split_indices.json`); the local clean source held 1770 of 2000
materials, so the clean cohort has 255 of them (344 of 389 test materials for `fno`/`fno_ttt`). Noisy data are complete (389 test, 300 cohort).
Inputs and the noisy FNO prediction for material 2 match Junbo's packaged example exactly (prediction to 1e-6).
Errors follow Junbo's `report.py`: relative L2 error of $D(c)$ and RMSE of $t_+^0(c)$ on 301 points over each material's observed concentration range.

## Results on the solver cohort (`results/accuracy_cost_jax_jobs.csv`)

| Data | Method | n | median D error | mean D error | median t₊⁰ RMSE | mean t₊⁰ RMSE | s / material |
|---|---|---|---|---|---|---|---|
| clean | FNO | 255 | 9.50 % | 11.22 % | 0.067 | 0.077 | 0.015 |
| clean | FNO-TTT | 255 | 15.29 % | 16.77 % | 0.112 | 0.121 | 2.4 |
| clean | diff + 0.5 | 255 | **0.020 %** | 0.081 % | 0.00014 | 0.00058 | 176 |
| clean | diff + FNO(c) | 255 | **0.019 %** | 0.052 % | 0.00013 | 0.00034 | 174 |
| noisy | FNO | 300 | 9.42 % | 11.23 % | 0.066 | 0.078 | — |
| noisy | diff + FNO(n) | 300 | **0.31 %** | 0.41 % | 0.0020 | 0.0032 | 148 |

All JAX fits ended with a valid solve (no failed line searches); 62–74 of 255 clean fits and 38 of 300 noisy fits stopped at Junbo's
150-iteration cap. On all 344 clean test materials, FNO 8.96 % and FNO-TTT 15.02 % median D error (`results/accuracy_cost_fno_refinement.csv`).

Takeaways: TTT on the PDE residual makes the FNO worse (as in Junbo's 20 × 13 run); the JAX solver recovers D to ~0.02 % on clean data
from either start, so the FNO start mainly helps the worst cases (mean 0.05 % vs 0.08 %); with the corrected Gaussian noise the solver
still reaches 0.31 % median D error. Wall time per material on a 10-core Mac CPU: ~3 min (one material per core).

## Files

- `jax_solver_jobs_mac.ipynb` — data build, FNO starts (MPS), the three JAX-solver jobs (CPU), scores
- `fno_raw_ttt_jax_solver_290_local.ipynb` — clean data build, raw FNO, TTT rate search and TTT (MPS)
- `ttt_core.py`, `jax_worker.py` — helpers imported by the notebooks
- `results/<domain>__1__<method>.npz` — predictions (`ids`, `theta`, `lo`, `hi`; solver files also `concentration_rmse`, `evals`, `status`, `elapsed_s`)
- `results/<domain>__1__lbfgs_jax_*_fits/` — one JSON per material (start, fitted θ, misfit, evaluations, L-BFGS-B message, timing)
- `results/ttt_rate.json`, `results/timing.json`, `results/accuracy_cost_*.csv`
- The 290 × 151 input arrays are not committed; the notebooks rebuild them from the source folders.
