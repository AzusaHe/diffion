# Hybrid and neural inverse fits on corrected Gaussian observations

The [hybrid solver](precision/field.py) estimates the concentration field and all eight transport coefficients together. [Test settings](precision/test_split.py) select the three variants. **The paper's hybrid method uses the row labeled `no_prior`**, with FNO initialization, a tanh field, zero penalty for leaving the starting coefficients and at most 20 constrained Gauss–Newton iterations. The default arguments of the lower-level `fit` function are for the earlier pilot. Use `field.fit(data, dt, start, **test_split.ARMS["no_prior"])` for the paper settings.

| Study | Files | Scope |
|---|---|---|
| Hybrid versus JAX | [Summary](precision/summary.csv), [individual scores](precision/per_material.csv), [code and protocols](precision/README.md), [study report](precision/results.html) | The original study highlights the penalized variant labeled `tanh`. The paper reports the zero-penalty variant. |
| Integral and profile PINNs | [Summary](heldout/aggregate.csv), [individual scores](heldout/per_material.csv), [training and scoring](heldout/README.md) | Standard and modified fields, FNO and integral initialization |
| Pilot | [Summary](aggregate.csv), [individual scores](per_material.csv) | First eight validation materials only |

To reproduce the one-current paper comparison, filter to `currents = 1` and `benchmark300 = 1` in the per-material files. Use `n = 300` in the hybrid summary or `cohort = benchmark300` in the neural summary. The 389-material group includes the same 300. The archives retain the three-current comparisons separately. The original study includes a forward replay of the penalized variant only.

Run `python -B verify_tables.py` here with NumPy to check the saved estimates, curve scores, cohort membership and medians against the repository material index. This requires neither training nor the raw measurement archives.

For experiments, place the external `latest_synthetic_ml` folder beside the repository root. The expected directories are `latest_synthetic_ml/data/clean` and `latest_synthetic_ml/data/Corrected_noisy_data/290_151_noised`. The original training records and result tables are included. Neural weights, per-fit files and raw observations are excluded. Run any regeneration in a separate copy because scripts write their results next to their source. Historical protocol hashes describe the original runs. Portability edits changed the paths of several scripts and fresh runs record new checksums.

## Integral initialization and diffusion-profile pilot

The pilot used eight validation materials. The experiment used the first eight validation materials in the existing split (16, 23, 24, 31, 40, 77, 78, 86). They contributed to FNO checkpoint selection. No test material entered this pilot. Each one-current movie is the first member of the corresponding three-current selection.

## Files and main result

- [Paired figure](paired_errors.png) compares the standard and revised PINNs material by material. Each column has its own scale.
- [Aggregate estimates](aggregate.csv) reports means, medians and elapsed times. [Individual estimates](per_material.csv) includes all eight normalized coefficients, evaluation ranges and starting values. [Paired changes](paired.csv) uses candidate minus reference, with strict decreases counted as wins.
- [Predictions for the two unused currents](replay.csv) and [replay metadata](replay.json) use only the one-current fits. They compare the properties via a common solver, without the learned fields.
- [Historical fit timings](historical_timings_300.csv) and [conditioning](conditioning_300.csv) come from the existing 300-material study. They are separate from the eight-material pilot.

| Method in CSV | Start | Concentration field | Updates |
|---|---|---|---:|
| fno | Saved coefficient-trained FNO, seed 0 | No field fit | 0 |
| weak | Bounded integral fit from FNO | No field fit | 0 |
| baseline | FNO | Original tanh | 500 |
| balance_joint | Integral fit | Original tanh | 500 |
| balance_scaled | Integral fit | Current-scaled tanh | 500 |
| fno_diffusion | FNO | Diffusion profile and current-scaled tanh correction | 500 |
| balance_diffusion | Integral fit | Diffusion profile and current-scaled tanh correction | 500 |

The integral fit alone accounted for most of the reduction in property errors. The revised neural field reduced concentration and wall RMSE relative to the current-scaled control on 8/8 materials for both current counts. Against the standard PINN, the combined method reduced both property errors on 7/8 and 6/8 materials. Against the integral estimate alone, joint refinement reduced both errors on 0/8 and 1/8. The estimates reflect one noise realization and one field initialization per material.

## Measurements and timing

Each neural run uses two 3–44–47–46–1 networks, eight logits and the original nonlinear strong residual, wall loss and reconstructed velocity. The integral stage sets the spatial mean to one only during its standalone inversion. The neural stage receives the original native corrected-noisy 290 × 151 data with the original mask and current densities. The clean 1,160-cell target is averaged in groups of four only for scoring. Field RMSE pools valid measurements in each material, with 29 bins at either end for the wall diagnostic. Material coefficients and clean fields are evaluation labels only.

Property errors use 301 uniformly spaced points over the observed noisy interval clipped to the physical range. D is relative L2 in percent and t+ RMSE is dimensionless. The initial rows of the raw measurements contain the starting random neural fields. The aggregate tables leave their field scores blank. The auxiliary v_rmse_nd column records the absolute RMSE of dimensionless velocity against the reconstructed target at the saved snapshot.

Times are seconds on the original machine with CUDA synchronization. They include optimizer setup, graph capture or replay, and snapshots at updates 0, 375 and 500. The initialization column measures each integral fit, including construction of its matrices. Input loading, velocity reconstruction, offline FNO training, cached FNO inference and post-fit scoring are excluded. The FNO row records zero additional work. Each total is computed per material before taking a median. Component medians need not add to the median total.

The standard fits took 34.88 s combined for one and three currents. The revised fits took 43.06 s including integral initialization. The latter median time per material was 2.32 s at one current and 3.14 s at three, including 0.010 s and 0.024 s of initialization respectively.

## Forward check

The CPU evaluation runs all selected one-current estimates on the two other currents from that material. It uses the native 580-cell conservative midpoint solver and pooled clean concentration RMSE over all valid times including time zero. The method named weak above is called balance_only in the replay outputs. All 128 trajectories, including true-coefficient controls, completed. The solver clips the input of the material law to its domain, but it does not clip the state. Retained flags include excursions at internal steps. Every estimated method produced a negative state on one trajectory for material 40. A small median error cannot establish physical admissibility.

## Reproduction within the project

Keep this folder under `one_current/publication`. The GPU scripts import ../c_only_fit/fit.py and the repository's one_current/clean_gaussian and one_current/pinn_runs packages. They need ../c_only_fit/frozen_c_pinn/starts.npz, the corrected material index, and the clean and corrected-noisy source files. The archived FNO provenance in the c_only_fit study records controls and hashes. The saved starts are eight-dimensional predictions.

Run from this directory in a fresh copy without prior fit directories to remeasure training. Existing matching .pt files are reused, including recorded timing. Use the original training environment with Python 3.10.21, PyTorch 2.1.0, CUDA 12.1, NumPy 1.26.4 and SciPy 1.15.3. The original GPU was an NVIDIA GeForce RTX 4090. TF32 was disabled. The figure script also uses Matplotlib.

```powershell
python -B baseline.py
python -B balance.py
python -B current_control.py
python -B diffusion.py
python -B summarize.py
python -B figures.py
```

The last two commands only score and plot existing results. The figure script also reads the 300-material JAX and PINN timing archives. For the independent CPU replay use the project Numba environment with NumPy 2.3.3 and Numba 0.62.1.

```powershell
python -B replay.py
```

Each fitted folder has a protocol and stage measurements. Training creates local weight snapshots. The prefit CSV records nonlinear solver calls and the norm of the penalized residual. Training does not modify the underlying repository solver. The modified trial functions are installed only in the running Python process and restored when the run finishes.
