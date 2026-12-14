# Conservative hybrid PINN for electrolyte inversion

Open **results.html** for the standalone report and **figures.pdf** for its two charts. This directory is an independent study of the supplied corrected-noise measurements. In this original study, tanh is the penalized version. The paper uses the zero-penalty hybrid labeled **no_prior**. Both use the same field and FNO start.

## Experimental question

Can a constrained simultaneous fit reach the accuracy of the project's JAX L-BFGS-B solver without repeatedly marching a full nonlinear, 580-cell trajectory? The new model uses a separate trainable spatial readout at each internal time and current. It is a discrete-time neural field and numerical collocation hybrid. The linear spectral control has comparable accuracy, so these results do not establish a benefit from the neural activation itself.

The original coefficient-trained FNO, seed 0, supplies the starts. Each fit sees only the selected native corrected-noisy 290 × 151 measurements with their valid times, the applied currents, the FNO estimate and the prescribed forward laws. One current is nested in the triplet. There are 156 validation and 389 test materials. The first eight validation cases were used in the pilot and are included in validation summaries. The test set contains the 300 previously evaluated by JAX. FNO training used 1,402 different materials. Neither the synthetic coefficients nor clean concentrations enter the inverse fit. The archived trials were verified against source hashes, current selection, masks and evaluation bounds. Scoring is per material over its particular observed range.

## What to inspect

- **field.py** defines the activation, PDE constraint, analytic Jacobian, observation operator and bounded update. **experiment.py** separates fitting from truth-based scoring. **test_split.py** freezes the three collocation variants. The [protocols](protocols/) directory preserves the original solver settings and hashes. New test fits save per-material JSON records and NPZ field arrays locally.
- **weak/** includes the separate fast integral estimate with approximate noise weighting. This control uses no learned field. **jax_reference.py** extracts and verifies archived JAX estimates. **replay_check.py** independently runs the true, JAX and hybrid coefficients through one 580-cell midpoint model for the fitted currents.
- **per_material.csv** combines 6,046 records. These include seven methods at 389 × 2, plus 600 JAX records. **summary.csv** distinguishes the nested 300 and full 389. Fit time excludes the cached FNO. A blank field denotes an unavailable or inapplicable metric. The four three-current JAX timeouts lack iteration counts, so the summary omits that iteration statistic. These fits remain in all performance results. The weak fit's iterations column reports residual evaluations. The previous standard and combined PINNs each used 500 Adam steps. Work per step differs by method.
- **paired.csv** records strict wins, median within-material differences, and differences of medians with separate bootstrap intervals. The report presents the latter. Roundoff-level differences between the two spectral parameterizations can flip a strict win. The bootstrap is conditional on one fixed split, FNO and noise realization. It does not quantify training-seed or noise uncertainty.
- **validation_summary.csv** includes the first 8 and full 156. The tanh and linear field fits used the same observations. The denser check tested 32 features, 42 startup steps and at least two substeps per observation interval. Increasing resolution did not materially change typical accuracy. The held-out variants all use a 20-iteration cap, up from ten in the initial validation test. No held-out truth was used to choose the stopping time.

## Field and optimization details

Let M be the integrated excess concentration. With φⱼ(x) = cos(j arccos(2x−1)), j = 0 through 25, each current and discrete time has a vector w with M = 1.5 x(1−x) tanh(w·φ/1.5). The nodal preactivation z and w are equivalent through an invertible, fixed Chebyshev feature matrix. The stored z arrays are the fitted preactivations. Recover w as z @ field.operators(26)[5].T. The median number of trainable field weights was 3,822 and 10,452 at one and three currents, respectively, plus eight shared transport coefficients. A given fit has no trainable temporal interpolation between nodes.

With c = 1 + Mₓ, the predicted average in bin j is 1 + 290(Mᵣ − Mₗ). This preserves mass and incorporates the spatial measurement operator. The initial M is zero. The first interval uses a cubic time grid. The number of steps in interval k starting at k = 1 is max(1, round(32/k^1.4)). The backward difference order increases to four, using actual time offsets. The solvent law yields the reduced residual in the report. The spatial integral uses the antiderivative of the interpolant with zero endpoint integrand. Inventory conservation is exact up to rounding. The interior collocation and time derivative have discretization error, and constitutive matching at the walls is approximate.

The joint update eliminates the linearized field constraint with a block lower triangular solve against nine right-hand sides. These encode the fixed-parameter correction and eight parameter directions. The reduced 8-variable constrained Gauss–Newton step uses the sum of squared bin errors plus the squared FNO distance weighted by 0.003². The linear control replaces the scaled tanh with the identity. The no-prior control starts at the FNO with zero penalty. Local coefficient bounds are [0,1]. We re-evaluate the residual, predicted bounds and inventory at the last iterate. This method uses numerical linear solves and a time-discrete PDE model. It does not run the JAX solver or use its predictions for estimation.

## Reproduction

Run in this directory. For figures from the saved tables alone, run display.py, report.py and time_tradeoff.py. For a fresh experiment, see the [input layout](../README.md). The test script uses the supplied validation predictions and existing FNO test predictions. The test, pilot and validation scripts require the external observations. The four validation sweeps must precede collect.py, which aggregates fresh per-fit files. Run the 580-cell replay only after regenerating heldout/replay.json using the portable scripts as described in [the neural study](../heldout/README.md). Its hash audit requires the matching replay source files.

Use Python 3.10.21, NumPy 1.26.4 and SciPy 1.15.3 for the main study. Matplotlib 3.10.9 makes the figures. Validation start generation uses the prior PyTorch 2.1.0 GPU environment and the two corrected-grid FNO checkpoints. Test starts are read from the original prediction archives.

1. Use the included validation.npz predictions or run python -B val_starts.py to regenerate them. Run python -B experiment.py to repeat the initial eight cases.
2. Run the four sweeps below from a Python script with a main guard, then run python -B verify_physics.py for the independent derivative and flux check.
3. Run python -B test_split.py, python -B weak/heldout.py and python -B jax_reference.py.
4. For the independent replay, use the original CPU environment with NumPy 2.3.3 and Numba 0.62.1 to run python -B replay_check.py.
5. Run python -B collect.py, python -B display.py and python -B report.py. The last two scripts use completed tables. The web page contains no external assets.

```python
import sweep
if __name__ == "__main__":
    sweep.sweep("validation", "v_default", {}, 6)
    sweep.sweep("validation", "v_dense", dict(n=32, extra=42, sub=2, iters=16), 6)
    sweep.sweep("validation", "v_control", dict(a=0, iters=16), 6)
    sweep.sweep("validation", "v_unregularized", dict(ridge=0, iters=16), 6)
```
