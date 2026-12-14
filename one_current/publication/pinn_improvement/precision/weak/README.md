# Weak regression control

This CPU control estimates the eight transport coefficients directly from noisy concentration measurements and a cached FNO prediction. It does not train a neural field or run a forward simulator. It therefore separates gains due to enforcing conservation from gains due to a learned field.

## Reproduction

From this directory, run Python with NumPy and SciPy installed.

* `python -B pilot.py` evaluates the two variants on the first eight validation materials. Tables are `weak_validation.csv` and `local_cov_validation.csv`.
* `python -B heldout.py` evaluates only the simpler, scalar-weighted estimator on all 389 test materials at one and three currents. This uses `../experiment.py` for cohort selection, FNO starts, masks and input hashes. It checks those against `../../heldout/per_material.csv`. The first 300 IDs in split order have paired local JAX references. The script saves `heldout_weak.csv` and `heldout_weak.json`.

The pilot informed the choice of quadrature, mode count, covariance model and regularization. Eight cases provide limited evidence about these settings. No test labels enter fitting. The final experiment keeps all eight spatial modes, all time intervals and a single set of settings for every material and current count.

## Estimator

The native corrected noisy field contains 290 bins and up to 151 valid times. The observation operator from the raw synthetic grid corresponds to 4-cell averages. The weak estimator reads the supplied noisy bins directly. For the weak balances only it restores the conserved mean of one at each time and imposes the known uniform initial state. Let S(c) be solvent mass concentration, and let C(x) and U(x) denote the spatial integrals of c and S(c) from 0 to x. Integrating solvent conservation from the wall gives v = −(∂U/∂τ)/S. Substitution into integrated salt conservation gives

    ΔC − ∫ [c/S(c)] dU = ∫ [D(c) α(c) ∂c/∂x + ι (1−t₊(c))] dτ.

Each interval and each interior face contribute. Projection against sin(kπx), k from 1 through 8, avoids fitting pointwise second derivatives of measurement noise. Spatial integrals are cumulative sums, with arithmetic-mean concentrations on interior faces. Time quadrature integrates local polynomial interpolants over six nodes in √τ using Gauss quadrature. Stencils shorten when a trajectory has fewer than six recorded times. A 24-node Chebyshev interpolant makes the nonlinear D dependence inexpensive to evaluate. The salt and solvent balances use the same density and diffusivity definitions as the project.

For each spatial mode with frequency ω = kπ, linearizing the residual about c = 1 yields an approximate noise operator α(1)/ω times L, with L = Δ + D₀ ω² Q. Here Δ takes temporal differences, Q integrates over intervals, and D₀ is the FNO diffusivity at c = 1 in nondimensional units. Both matrices omit their initial-state column since this state is known. Multiplication by the inverse Cholesky factor of L Lᵀ and by ω/α(1) approximately whitens each mode. The method pools all available intervals of every selected current. It uses QR compression followed by bounded nonlinear least squares on [0,1]⁸ with analytic coefficient derivatives and a 10⁻⁴ residual multiplier on deviations from the cached FNO prediction. Each optimization has a 200 function-evaluation cap.

The more expensive validation-only control in `local_cov.py` uses 12 modes, a 5×10⁻⁵ prior residual multiplier and two reweighting steps. It approximates the local covariance of the projected residual via concentration derivatives of the transport terms and the instantaneous solvent storage. Its second step applies a linearized field correction. These variants differ in several settings, so their comparison does not isolate the covariance alone.

## Scoring and limitations

Property scores use 301 evenly spaced concentration values over the original noisy observed interval clipped to [0,2]. D is relative L₂ error in percent. Absolute t₊ RMSE and relative L₂ error in percent are both saved. Each inference time includes construction of the weighted regression and optimization on a single CPU thread. It excludes input reading, cached FNO inference, scoring and output writing. The estimator provides transport curves only. It does not return a physically evolved field. Very short movies can be sensitive to unresolved startup dynamics and insufficient concentration coverage.
