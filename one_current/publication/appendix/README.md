# One-current PINN results and method budgets

The first 300 test materials form the matched cohort. The expanded test set of 389 includes those same 300. Every run uses a single selected current per material. Multiple fits of the same material share its current selection.

## Check the published results

Run these commands from this directory. The first command needs only Python 3 and the six CSV files.

```sh
python check_tables.py
```

The checker tests that every method covers the same material and current IDs within its cohort. It recomputes the median errors and fit times available in the individual records, plus both-property improvement counts. It checks pilot coverage and the number of budget rows. The starting relative error in the transference number and mean pipeline costs are summary-only fields.

## Rebuild the tables from saved predictions

Install NumPy in your Python environment. The compiler reads precomputed scores from [the study tables](../tables/), auxiliary results from [pinn_improvement](../pinn_improvement/) and benchmark predictions from [clean_gaussian](../../clean_gaussian/). It uses the 60 matching NPZ files with their JSON metadata in `pinn290_refinement_results`, the split and current index in `corrected_noisy_results/material_index.npz`, and the cost CSVs in the benchmark directory. If the prediction archives are stored separately, supply the directory containing these files using `--benchmark`. The `--publication` option accepts a folder containing both `tables` and `pinn_improvement`. The compiler needs no training checkpoints, raw observations or GPU.

```sh
python compile_data.py
python compile_data.py --write
```

The first command rescores the archived native-grid predictions and verifies the generated summaries without changing the published files. The second replaces the five generated CSVs after verification. The budget table is a transcription of the schedules used in Section 2.6. Source labels beginning with `diffion-ms/` refer to the root of this repository.

## Table guide

| Paper | Files | Coverage |
|---|---|---|
| Table 1 | [Method budgets](method_budgets.csv) | Training schedules per model, caps per refinement and observed work under the main comparison protocol |
| Tables 11–12 | [Matched summaries](native_290_summary.csv) and [individual fits](native_290_by_material.csv) | 32 clean and 28 corrected Gaussian configurations with 300 fits each |
| Tables 13–14 | [Expanded summaries](expanded_test_sets.csv) and [individual records](expanded_by_material.csv) | Nine estimates on 389 materials, including the first 300 marked by `benchmark300=1` |
| Tables 15–17 and CNN pilot | [Pilot results](test_pilots.csv) | 109 summaries with their own sample sizes, grids and update schedules |

### Scoring and timing

- The matched run key comprises `data`, `start`, `anchor` and `finish`. Add `material_id` for a single fit. The selected current column is an index into the material’s stored observations.
- Each property curve is evaluated at 301 evenly spaced concentrations in the observed range clipped to 0–6 mol/L. `D_pct` and `t_relative_pct` are relative L2 errors in percent. `t_RMSE` is the absolute transference-number RMSE. A zero in `D0_pct` or `t0_RMSE` denotes the starting estimate. `both_below_start` counts strict improvements on both diffusivity relative error and transference-number RMSE.
- All 60 matched configurations refine the 290 × 151 field for 500 Adam updates. Center sets all eight coefficients to 0.5. FNO-D adds measured derivatives to the inverse-model inputs. Test-time training (TTT) adds 150 AdamW updates. Four clean configurations use a 20 × 13 initialization. Anchoring penalizes changes from each run’s own starting curves. The correction weight applies to the observation loss in the final stage.
- Matched fit times include correction setup and exclude initialization. Mean pipeline times include initialization. The expanded comparisons charge integral initialization where used and exclude the cached FNO prediction. A zero time on the initial prediction denotes zero refinement work. The initial FNO and standard FNO-start PINN appear in both the matched and expanded tables.
- Pilot timing is the mean per material including preparation. Check `n_scored` and `n_timed` before comparing pilots. Table 17 uses 40 × 104 clean and 40 × 26 corrected noisy observations. The CNN pilot used clean data only.
