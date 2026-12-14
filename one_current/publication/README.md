# Recovering electrolyte transport properties from concentration fields

[Read the paper](paper/Transport_inversion.pdf) · [Method budgets](appendix/method_budgets.csv) · [One-current PINN appendix](appendix/README.md) · [Hybrid solver](pinn_improvement/precision/field.py)

The paper compares seven methods on the same 300 test materials. For each material we used one selected current density, the native corrected Gaussian observations at 290 × 151 and the concentration interval observed for that trajectory. Each refinement in Figure 1 starts from the same frozen FNO prediction. Fit time excludes supervised training and producing that starting prediction.

![Accuracy and elapsed time for the seven methods](paper/fig1methods.png)

The hybrid jointly estimates the concentration field and eight transport coefficients. It uses 26 spatial features at each internal time and enforces the discretized balances as equality constraints. [The paper configuration](pinn_improvement/precision/test_split.py) is `no_prior` with zero penalty on changing the initial coefficients and a 20-step cap. The original exploratory reports include a separate penalized variant called `tanh`.

### Does the hybrid need an FNO start?

In a [paired follow-up](pinn_improvement/precision/start_comparison/README.md), setting all eight coefficients to 0.5 yielded essentially the same final errors as FNO initialization. Both starts converged on all 389 materials. On the matched 300, the FNO saved a median 7.41 ms per material (95% bootstrap interval 5.35–8.97 ms), excluding inference.

![Median errors and CPU times with paired bootstrap intervals for 300 test materials](pinn_improvement/precision/start_comparison/error_bars_300.png)

## Locate results and code

| Question | Results | Code |
|---|---|---|
| How do the seven methods compare? | [Medians, ranges and paired counts](paper/seven_results.json), [material scores](analysis/matched_materials.csv), [direct prediction costs](paper/supervised_models.csv) | [Matched evaluation](analysis/compare.py), [Figure 1](paper/fig1methods.py), [trajectory](paper/trajectory.py), [property curves](paper/fig3methods.py), [joint improvements](paper/fig4methods.py) |
| How much does the starting point matter? | [60 clean and corrected-noise settings](appendix/native_290_summary.csv), [18,000 individual fits](appendix/native_290_by_material.csv), [additional test cases and smaller pilots](appendix/README.md) | [Standard, correction and anchor runs](../clean_gaussian/pinn290_refinement.py), [scoring](appendix/compile_data.py) |
| What changes with the hybrid field and integral starts? | [Study guide](pinn_improvement/README.md), [expanded test set](appendix/expanded_test_sets.csv) | [Constrained field fit](pinn_improvement/precision/field.py), [integral initialization](pinn_improvement/balance.py), [profile PINN](pinn_improvement/diffusion.py) |
| Can the concentration network fit the field by itself? | [Initial fits](c_only_fit/results.html), [L-BFGS continuation](c_only_fit/lbfgs_continuation/results.html), [frozen fields](c_only_fit/frozen_c_pinn/results.html) | [Field training](c_only_fit/fit.py), [continuation](c_only_fit/lbfgs_continuation/continuation.py), [coefficient fitting](c_only_fit/frozen_c_pinn/invert.py) |
| How long does one synthetic solve take? | [Timing protocol](synthetic_timing/README.md), [three trials on material 226](synthetic_timing/timings.csv) | [Portable timing script](synthetic_timing/benchmark.py), [original generator](synthetic_timing/generator/) |
| Does curve supervision improve prediction? | [Comparison](../clean_gaussian/curve_loss_290_results/comparison.html), [learning curves](../clean_gaussian/curve_loss_290_results/training_history.html) | [Training](../clean_gaussian/curve_loss_290.py), [comparison](../clean_gaussian/curve_loss_290_report.py) |
| How do the numerical solvers and learned models transfer? | [JAX summary](../clean_gaussian/jax290_results/summary.csv), [clean/noisy transfer](../clean_gaussian/cross_domain_290_results/summary.csv), [experimental estimates](../clean_gaussian/experimental290_results/scored_results.json) | [JAX](../clean_gaussian/jax290.py), [cross-domain tests](../clean_gaussian/cross_domain_290.py), [experimental report](../clean_gaussian/experimental290_report.py) |

The [300-material dashboard](../clean_gaussian/Clean_Gaussian_Benchmark_300.html), [full benchmark](../clean_gaussian/Clean_Gaussian_Benchmark.html) and [experimental report](../clean_gaussian/Experimental_290_Benchmark.html) are standalone HTML files. Open local copies in a browser for interactive plots. The paper and Appendix J focus on one current. The broader archives retain the paired three-current studies. The expanded cohort of 389 includes the original 300. Validation pilots and smaller test pilots are identified separately.

## Verify the saved results

From the repository root, use Python with NumPy, SciPy and Matplotlib. These commands check the archived scores and the polynomial basis without fitting a model. The last command times a single forward solve and checks the concentration values against the recorded digest.

```sh
python one_current/publication/appendix/check_tables.py
python one_current/publication/appendix/compile_data.py
python one_current/publication/pinn_improvement/verify_tables.py
python one_current/publication/paper/check_spatial_coordinates.py
python one_current/publication/synthetic_timing/benchmark.py --repeats 1
```

To regenerate the paper's comparison tables and Figures 1, 3 and 4 from stored predictions, run the following commands in order. Figure 2 uses the original measurement for material 239 and requires the external corrected dataset.

```sh
python one_current/publication/analysis/compare.py
python one_current/publication/paper/results7.py
python one_current/publication/paper/supervised_models.py
python one_current/publication/paper/fig1methods.py
python one_current/publication/paper/fig3methods.py
python one_current/publication/paper/fig4methods.py
```

## External inputs

For fresh fits, follow the [benchmark guide](../clean_gaussian/README.md) and [hybrid study instructions](pinn_improvement/README.md). Place the original `latest_synthetic_ml` directory beside the repository. Use the supplied grid-specific noisy observations. The release includes scored outputs and training histories. New model weights, optimizer states, caches and raw observation archives stay local. Training and checkpoint diagnostics require the corresponding data and regenerated or locally saved checkpoints.

The experimental report contains 75 estimates from five measured constant-current records. The [manifest](../clean_gaussian/experimental290_inputs/manifest.json) identifies the source records. To regenerate the profiles from the saved parameters, pass the folder containing the original Operando and PEOLiTFSI ZIP archives to the first command. Subsequent commands use the benchmark's numerical environment and recreate the local profile arrays.

```sh
python -m one_current.clean_gaussian.experimental290_data --source /path/to/archives
python -m one_current.clean_gaussian.experimental290_neural_score
python -m one_current.clean_gaussian.experimental290_score_numerics
python -m one_current.clean_gaussian.experimental290_report
```
