# Clean and Gaussian-noisy transport benchmark

[300-material cohort report](Clean_Gaussian_Benchmark_300.html) compares accuracy and cost on the matched test materials. The PINN and numerical methods figures show starting and refined errors on each material’s observed concentration range. The 20 × 13 PINN pilot covers six matched materials. Rebuild the offline HTML from this folder with `python cohort300_report.py`.

Open `Clean_Gaussian_Benchmark.html#overview` for a side-by-side comparison of clean and corrected-noisy results at one and three currents. **Test-time training** compares each network before and after adaptation. **Derivative inputs** compares matched checkpoints with or without observation derivatives. **PINN refinement** compares starting points and the effect of anchoring. **All accuracy** includes the other methods, **Derivative-free solvers** shows solver starts, timings and function calls, and **Grid resolution** covers all five supervised grids. `all_accuracy_cost.csv` contains the displayed accuracy comparisons. `corrected_supervised_accuracy_cost.csv` contains every corrected supervised fit. Primary comparisons use seed 0. The grid and derivative-input comparisons include seeds 0, 1 and 2.

Place `latest_synthetic_ml` alongside the `diffion-ms` checkout under `Project`. The corrected Gaussian supervised models and the 290 × 151 derivative-free runs from the center and corrected 290-grid FNO starts use `latest_synthetic_ml/data/Corrected_noisy_data`. Each grid has its own supplied noise realization, timestamps and validity mask. The clean fits use `latest_synthetic_ml/data/clean`. Earlier Gaussian TTT, PINN, standalone native-CNN and other solver conditions used `latest_synthetic_ml/data/gaussian_noisy`.

## Cross-domain inference and the differentiable solver at 290 × 151

**Clean ↔ noise transfer** compares both training domains on each test domain. It runs the validation-selected FNO and CNN-MLP checkpoints for seeds 0–2, using the source model's feature normalization. Each test uses one or three currents from the same 389 held-out materials. The first 300 IDs also form the matched solver cohort. The in-domain replay checks the predicted coefficients against the archived predictions. The summary, individual predictions, timings and hashes are in `cross_domain_290_results`.

**JAX differentiable solver** includes the archived one-current `Zirong-JAX` fits. The 580-cell solver covers 255 clean materials from both center and FNO starts and 300 corrected Gaussian materials from the FNO start. The 290-cell solver uses the best of three starts for each noisy material. Its benchmark row selects the same 300 test IDs from the 389 archived fits. The full report also gives the original archive summaries. The matched report includes both complete noisy conditions. [Source revision](https://github.com/AzusaHe/diffion/tree/58673c07d603b1d4265c7ddd998f875964513e69)

The separate local JAX experiment uses the Crank–Nicolson forward model and implicit adjoint from `main` at `f913695`. All eight conditions are complete. The [2,400 fits](jax290_results/materials.csv) cover 300 materials, clean and corrected noisy observations, one and three currents, and center and FNO starts. The [summary](jax290_results/summary.csv) includes call counts, costs and convergence. Completion counts include runs that reached a limit.

For the single-current study see the [paper, hybrid code and full appendix](../publication/README.md). The hybrid is reported there separately from these earlier benchmark dashboards. Open [the curve-loss comparison](curve_loss_290_results/comparison.html), [training histories](curve_loss_290_results/training_history.html) or [the experimental benchmark](Experimental_290_Benchmark.html) locally to interact with the figures.

To refresh the branch results without training, fetch `Zirong-JAX` and run these commands from the repository root. The importer checks the archived fits against the local test IDs, current selection, coefficient truth and observed scoring bounds.

```powershell
git fetch origin Zirong-JAX
python one_current/clean_gaussian/import_zirong_jax.py
python one_current/clean_gaussian/report.py --native-290-only
python one_current/clean_gaussian/cohort300_report.py
```

From the repository root, run the transfer test in the supervised PyTorch environment and the solver in a CPU JAX environment with Equinox, NumPy and SciPy. The solver run for this report uses 12 concurrent fits and 64-bit JAX. Saved per-material fits allow the same command to resume. The last command refreshes both studies in the HTML using completed conditions.

```powershell
python one_current/clean_gaussian/cross_domain_290.py
python -m one_current.clean_gaussian.jax290 --workers 12
python one_current/clean_gaussian/report.py --native-290-only
```

## Reproduce the corrected supervised fits

From the repository root, use the following PowerShell commands after placing the five corrected grid folders in `latest_synthetic_ml/data/Corrected_noisy_data`. The trainer uses the published material, split and current index in `corrected_noisy_results/material_index.npz`. Each command runs both network families at one and three currents for seeds 0, 1 and 2.

```powershell
$bench = "one_current/clean_gaussian"
foreach ($space in 290,160,80,40,20) {
    python "$bench/corrected_grid_learn.py" --grid $space
}
python "$bench/trained_models/refresh.py" --publish
python "$bench/report.py" --corrected-noisy-only
```

The FNO and the finer-grid CNN-MLPs run on CUDA. The 20 × 13 dense MLP runs on CPU. The recorded environment used Python 3.10.21, PyTorch 2.1.0, CUDA 12.1 and an NVIDIA RTX 4090. Each fit uses float32, one CPU thread and disabled TF32. Training uses the original 100 epochs, 64-material mini-batches, and 2,200 AdamW steps. The eight normalized transport coefficients have equal weight in the MSE loss. AdamW uses learning rate 0.001, weight decay 0.01, betas (0.9, 0.999), epsilon 1e-8 and a per-step cosine schedule ending at zero. Model initialization uses the listed seed and the shuffle generator uses seed + 1.

Each grid's `preparation.json` records a SHA-256 fingerprint of the indexed source files in material-index order. Each run records the input fingerprint, selected validation epoch, training time and synchronized test time. The model folder includes the selected weights, the split, per-fit configuration and the 100 train, validation and test losses. Test losses are measured from saved copies of the same epoch states after validation selects the checkpoint. The time to score those curves is recorded separately as `epoch_evaluation_s`.

## Reproduce the corrected 290 × 151 derivative-free fits

The experiment uses the first 300 materials in the original test split. Each material is fitted at its single current and at the three-current set containing it. For each, Nelder–Mead, CMA-ES and Bayesian optimization start once at the eight-dimensional coefficient center (0.5 in every coordinate) and once at that material's seed-0 corrected 290 × 151 FNO prediction for the same currents. The 580-cell forward solver averages adjacent pairs of **simulated** cells to compare to the supplied 290 measured cells. The observed values enter the objective directly. The first objective call evaluates the start and counts toward the budget of 500 calls for Nelder–Mead or CMA-ES and 35 calls for Bayesian optimization. The RMSE target is 0.0001 and each fit has the original 300-second wall-time cap.

```powershell
python -m one_current.clean_gaussian.corrected_fine_df --currents 1 --workers 14
python -m one_current.clean_gaussian.corrected_fine_df --currents 3 --workers 14
python one_current/clean_gaussian/report.py --corrected-noisy-only
```

Use the CPU environment with NumPy 2.3.3, SciPy 1.16.2, Numba 0.62.1, cma 4.6.0, scikit-optimize 0.10.2 and scikit-learn 1.7.1. The per-material evaluations and timing arrays are in `corrected_noisy_results/derivative_free_290`. The reported property errors compare each material's inferred and true curves over its observed concentration interval for that current selection. `fine_df_accuracy_cost.csv` summarizes the conditions and `fine_df_materials.csv` gives each material's property errors, calls and timing. The original clean FNO starter used 20 × 13 inputs. The corrected Gaussian FNO starter uses 290 × 151 inputs.

## 290-grid inverse models and PINNs

The initial publication at commit `5f8fc2e` included 6 TTT comparisons, 24 derivative-input checkpoints and 88 PINN conditions (38,070 material-level scores). The expanded campaign adds 24 FNO + TTT anchored and matched-control conditions, for 142 conditions in total. The HTML's 290-grid download covers every published condition in that file.

The **290-grid PINN and inverse models** tab covers the new experiments on the same 290 × 151 observations. Completed conditions also appear in **Accuracy**. The inverse models use 1,402 training, 156 validation and 389 held-out materials. The PINNs use the original first 300 held-out materials. A one-current experiment uses the first current of the corresponding three-current selection. Each property score uses 301 points on that material's measured concentration interval clipped to [0, 2].

### 290-grid test-time training and derivative conditioning

TTT starts each material with an independent copy of its seed-0 290 × 151 network. It makes 150 AdamW updates minimizing the finite-volume residual on that material. As in the original protocol, the first 100 validation materials select the learning rate from 0.00001, 0.0001 and 0.001 by median log-D MSE. The frozen predictions are saved as the zero-update control. The report compares accuracy before and after TTT and gives the number of materials with lower error.

The derivative-input comparison adds four measured features per current to the original inputs. These are the first time derivative and the first two spatial derivatives of concentration, and the spatial derivative of the velocity reconstructed from concentration. Interior time differences use the actual neighboring time intervals. Endpoints use one-sided differences, and invalid observations are masked. The features have separate train-only RMS scales. A zero-initialized projection feeds the added features to the first layer, preserving the original network function at initialization. The FNO adds 44 real weights at one current and 132 at three. The CNN-MLP adds 108 at either current count. Each domain, current count and family is trained independently on the original 100-epoch schedule and seeds.

```powershell
$bench = "one_current/clean_gaussian"
python "$bench/ttt_290.py" --domain gaussian_noisy --arch fno --currents 1 3 --chunk 32
python "$bench/ttt_290.py" --domain gaussian_noisy --arch conv_mlp --currents 1 3 --chunk 32
python "$bench/ttt_290.py" --domain clean --arch fno --currents 1 3 --chunk 32
python "$bench/derivative_input_290.py" --domains clean gaussian_noisy --currents 1 3 --seeds 0 1 2
```

### 500-update PINNs and property anchoring

For each material, all PINN arms use the same concentration and velocity architecture, training schedule and collocation policy as the wider clean 290 × 151 experiment. The standard arm uses 500 joint updates. The three data-first arms share 236 field-prefit and 139 joint updates, then have separate 125-update correction branches with observation weight 0.01, 1 or 100. The seed-0 FNO, FNO + TTT and derivative-input FNO all use the matching 290 × 151 observations. A center start sets the eight normalized coefficients to 0.5. The 150 updates of a TTT start are charged separately.

Goel et al., *PDEInvBench* (TMLR, 2026, equations 5–6 and section 5.2), regularize a predicted parameter vector toward a frozen network prediction and evaluate derivatives as inverse-model inputs. Here the PINN anchor uses the **two curves from that run's own starting coefficients**. At center these come entirely from the eight coefficients at 0.5. At FNO and FNO + TTT starts they come from the plain and adapted predictions, respectively. Each of the three starts is compared at α = 0 and 1 for both domains, both current counts and all four PINN methods. The derivative-input FNO supplies an additional unanchored start for every method, domain and current count. On the observed interval, each property's change is measured by its relative L₂ distance from its reference. The loss adds the mean of the two distances with weight α. A fixed scale of 10⁻¹² m²/s is divided out of D before computing the ratio. A denominator floor of 10⁻⁸ is applied in the scaled units. Test material labels enter only the evaluation.

Use `python -m one_current.clean_gaussian.pinn290_refinement --help` to select the domain, starts, anchor and correction weights. The scored PINN outputs are in `pinn290_refinement_results`, and resumable per-material field weights are in the local cache. `python one_current/clean_gaussian/report.py --corrected-noisy-only` refreshes the report and the summary and material CSV files from completed conditions.

## Reproduce the original clean and historical experiments

### Corrected reruns of the downsampled PINNs

The corrected Gaussian entries for the earlier PINNs use the measured cells, timestamps and masks from the supplied grids. The coarse input is 20 × 13. The fine variant uses the supplied 40 × 26 grid, while its clean counterpart used 40 × 104. The three historical eight-material width and budget comparisons at 290 × 151 also use their corresponding supplied observations. Property scores use each material’s own observed interval for the current selection.

The eight candidate test IDs are 2, 3, 11, 21, 22, 32, 37 and 45. At one current on 20 × 13, materials 37 and 45 have only the initial observation, leaving six eligible PINN fits. All eight are eligible at three currents and on the two finer grids. Every learned start uses the corrected 20 × 13 seed-0 FNO. On the finer grids, the one-current fits for 37 and 45 start from the frozen FNO prediction. The other six have 150 TTT updates. A single initial frame supplies measured concentration and no reconstructed velocity target.

The equal-budget comparisons charge TTT and PINN together to the same 1,000 updates per material. The older variable-budget comparisons retain their original Adam and L-BFGS schedules. Where a value-only pilot and the derivative-study control have identical configurations, both entries refer to the same corrected fit. The 290-grid pilots use 400 or 500 PINN updates plus any TTT. The 500-update wider center pilot reuses the first eight saved corrected 300-material fits after verifying their material IDs, observations, settings and checkpoint outputs.

From the repository root, run the following in the PyTorch benchmark environment. Set `$solverPython` to a Python executable with NumPy and Numba installed for the forward-solver fields.

```powershell
$bench = "one_current/clean_gaussian"
python "$bench/corrected_pinn_starts.py" --solver-python $solverPython
python "$bench/corrected_binned_equal.py"
python "$bench/corrected_variable_pinn.py"
python "$bench/corrected_variable_pinn.py" --fixed-fields
python -m one_current.clean_gaussian.corrected_pilot290
python "$bench/report.py" --corrected-noisy-only
```

The scored archives and source hashes are in `corrected_binned_pinn_results`. **All accuracy** and `all_accuracy_cost.csv` contain the equal-budget PINNs and 290-grid pilots. `corrected_binned_pinn_materials.csv` gives individual equal-budget allocations and errors. **Derivative loss** and `derivative_accuracy_cost.csv` compare the variable-budget controls to their slope-loss fits. **Compute cost** identifies the original-schedule pilots separately.

Earlier standalone PINN and TTT exports retain their original observation provenance. Use `all_accuracy_cost.csv` and the HTML's domain selector for the clean and corrected-Gaussian comparison.

Run the following PowerShell commands from the `diffion-ms` root with a Python environment that has PyTorch with CUDA, NumPy, SciPy, Numba, cma, scikit-optimize and scikit-learn. CUDA is used for the FNO, native CNN and binned PINN. The numerical solver and the MLP use the CPU. The benchmark also ran the native one-current CNN-initialized PINN on the CPU. Measured times depend on concurrent CPU and GPU load.

```powershell
$bench = "one_current/clean_gaussian"
python "$bench/prepare.py"
foreach ($seed in 0,1,2) {
    python "$bench/learn.py" --arch mlp --device cpu --seed $seed
    python "$bench/learn.py" --arch fno --device cuda --seed $seed
}
python -m one_current.clean_gaussian.physics_runs --workers 14 --cohort 300
python "$bench/pinn_benchmark.py"
foreach ($domain in "clean","gaussian_noisy") {
    python "$bench/cnn_prepare.py" $domain
    python "$bench/cnn_train.py" $domain 1 --micro 32
    python "$bench/cnn_train.py" $domain 3 --micro 16
    python "$bench/cnn_pinn.py" $domain 1 --device cpu
    python "$bench/cnn_pinn.py" $domain 3 --device cuda
}
python "$bench/derivative_benchmark.py"
python "$bench/derivative_physics.py"
python "$bench/equal_budget_binned.py" --device cuda
python "$bench/equal_budget_native.py" --device cpu --workers 8
python "$bench/report.py"
```

Predictions in `results` use `DOMAIN__CURRENT_COUNT__METHOD` names. Each NPZ stores the material IDs, eight inferred unit-interval coefficients, and observed dimensionless concentration bounds. Each companion JSON records timing and settings. Raw numerical timings are individual worker wall times. Batched neural timings are divided by the evaluated cohort size in the report. Learned warm-start costs appear separately from the final fit in the CSV download.

## Supervised grid comparison

Open **Grid resolution** in the HTML to compare the 20 × 13, 40 × 26, 80 × 52, 160 × 104 and 290 × 151 fits. Grid dimensions are spatial bins × maximum observed time frames per current. Every fit uses the same 1,402 training, 156 validation and 389 held-out materials. The one-current input takes the first of each material's three selected currents. Each domain, current count, resolution and seed has a separately fitted model. The CSV `grid_accuracy_cost.csv` contains the 120 seed-level comparisons across all five grids.

The clean spatial bins span 58, 29, 14.5, 7.25 and 4 native cells. Clean inputs use volume-weighted spatial averages and frames sampled over each trajectory's valid observations. Corrected Gaussian inputs copy the supplied spatial cells and all valid supplied time frames directly from each grid's folder. The smaller corrected grids use their supplied common time grid, so recording can end after the initial frame for an early-censored current. Each network uses the original reconstruction of velocity from the observed concentration. The own-range score uses the measured concentration interval of the current selection, grid and material being evaluated. The common-range score uses the intersection of those intervals across the five grids for that material, noise domain and current selection.

The FNO retains width 11, four spectral blocks and 5 temporal × 6 spatial Fourier modes on the input grid. It has 65,741 real trainable parameters for one current and 65,851 for three at every resolution. The Conv-MLP applies the same learned 4-to-3-channel, 3 × 3 kernel and bias across currents and passes within each model. Its final pass uses stride (2 time, 3 space) on 26 × 40 features. At 80 × 52 there is one preceding pass with stride (2, 2). At 160 × 104 and 290 × 151 there are two. The 290 × 151 encoder also pools the resulting 38 × 73 features to 26 × 40 with validity weighting before the final convolution. A pooled time-validity mask supplies the fourth channel between passes. Each current contributes 546 encoded features and one scalar current to the dense head. The four Conv-MLPs have 23,999 parameters with one current and 67,759 with three, an increase of 111 over the original dense MLP.

To reproduce the original finer-grid clean fits after preparing the original benchmark index, use the following commands.

```powershell
$bench = "one_current/clean_gaussian"
python "$bench/grid40_prepare.py" --space 40 80 160 290
foreach ($space in 40,80,160,290) {
    python "$bench/grid40_learn.py" --grid $space --device cuda --domain clean
}
python "$bench/report.py"
```

The clean command runs seeds 0, 1 and 2 for both networks and both current counts. The checkpoint with the lowest validation coefficient MSE is used for inference. The original clean predictions and timings use `grid{space}_results/seed{seed}`. Corrected Gaussian predictions and timings use `corrected_noisy_results/grid{space}/seed{seed}`.

The separate 290-bin derivative-free study is described [below](#derivative-free-refinement-on-290-spatial-bins).

## Equal-budget PINN comparison

The binned PINNs use eight held-out materials with both observation domains and both current counts. Each one-current case uses the first current of its material's triplet. The native CNN-initialized PINN requires at least one steady, nonzero-current profile. Materials 37 and 45 have none among their selected currents in either protocol. The matched six-material cohort in Accuracy compares all PINNs on materials 2, 3, 11, 21, 22 and 32.

Every fit uses 1,000 Adam or AdamW updates. FNO + TTT starts reuse the prior material-specific estimate and charge its 150 AdamW updates, leaving 850 PINN updates. Center and frozen CNN starts have 1,000 PINN updates. Every field prefit, warmup, joint or material-only fit and correction counts. Binned methods divide the available steps in proportion to the original Adam stage lengths, with integer rounding. The native CNN-initialized PINN uses 143 field steps, 286 warmup steps and 571 joint steps. All equal-budget schedules use zero L-BFGS iterations.

The shared supervised checkpoints are reused across materials. Solver-initialized corrections use a forward solution at the corresponding FNO + TTT estimate. The pipeline time includes initialization and, where applicable, that forward solve. Equal update counts can have different runtimes because grid sizes, field architectures and residual evaluations differ. Per-material predictions and actual update counts are in `equal_budget_results`. The native results also record checkpoint eligibility for each material. `equal_budget_accuracy_cost.csv` contains the 148 PINN conditions and 64 supervised and numerical baseline rows from the Accuracy tab.

## Observed spatial derivative experiment

Open **Derivative loss** in the HTML report to compare c/v networks fitted with and without observed spatial slope targets. Both arms use the same eight held-out materials, selected currents, field architectures, optimizer schedules, and per-material concentration intervals. Standard and staged controls fit concentration values. Data-first, fine-grid and correction controls also use velocity values reconstructed from observed concentration. The new frozen-field two-stage variant fits c and reconstructed v, then holds the two networks fixed while fitting the eight material properties.

After generating the original benchmark inputs, the commands below rerun this experiment from the repository root. Use `--force` to rebuild the field checkpoints as well as the reported predictions when result files already exist.

```powershell
$bench = "one_current/clean_gaussian"
python "$bench/derivative_benchmark.py" --force
python "$bench/derivative_physics.py"
python "$bench/report.py"
```

`derivative_controls` and `derivative_results` contain the matched predictions and timings. `derivative_accuracy_cost.csv` gives one row per condition. The HTML tab also exports individual material pairs, including observed concentration bounds, property errors, fitted value errors, and spatial slope RMSEs. The fixed-field diagnostic uses fresh residual points to score fitted and true properties on exactly the same learned fields.

## Derivative-free refinement on 290 spatial bins

This section describes the original clean and historical Gaussian runs. The current Gaussian results use the [corrected 290 × 151 procedure](#reproduce-the-corrected-290--151-derivative-free-fits). The fine-grid experiment uses the first 300 held-out materials from the original solver cohort. Each material contributes paired clean and historical Gaussian observations at one selected current and at the triplet containing that same current. The original observed field averages consecutive groups of four of the 1,160 native spatial cells. Each current contributes all valid recorded frames, up to 151. Runs that ended early contribute only their recorded interval. The forward model advances 580 finite-volume cells and averages pairs of cells to compare with each observation.

Each optimizer runs from five starts. FNO, MLP, FNO + TTT and MLP + TTT supply archived eight-coefficient predictions made from the original 20 × 13 inputs for that domain and current count. The uninitialized baseline sets all eight coefficients to 0.5. All three optimizers include the initial objective evaluation in the budget and may return that start. Bounded Nelder–Mead and CMA-ES have 500 evaluations each. Bayesian optimization has 35 evaluations including the start and 16 subsequent random points. The common concentration RMSE target is 0.0001 and the time limit is 300 seconds per fit.

The report scores the before- and after-refinement curves on the observed interval for the same material, domain and current count, intersected with the model's concentration domain [0, 2]. The fine-grid refinement time is measured in worker wall seconds. The report lists the original initializer cost separately. A fit can improve its concentration residual and still increase the error in one of the recovered transport properties.

Run from the repository root with the paired source data, the original split index and the archived starting predictions in place. The runner prepares the 290-bin data and resumes individual fits from local checkpoints. Its 60 result files in `fine_df_results` each cover 300 materials. The accompanying JSON files record fit costs and stopping reasons.

```powershell
python -m one_current.clean_gaussian.fine_df_run --workers 18
python -m one_current.clean_gaussian.fine_df_validate
python one_current/clean_gaussian/report.py --fine-only
```

## 400-update concentration and velocity PINNs on 290 spatial bins

This experiment uses the same eight PINN test materials (2, 3, 11, 21, 22, 32, 37, 45). Each material uses its original current triplet and the first current of that triplet. Both domains use 290 spatial averages and every valid native timestamp up to 151. Each field network takes position, time and current. The concentration target is the observed bin average. Velocity is reconstructed independently for each selected current from that domain's observed concentration and time intervals.

Every fit uses 400 new Adam updates. Standard training fits both field networks and the eight material coefficients jointly for all 400 updates. The observation loss has weight 1 and the three physics terms each have weight 100. The standard checkpoint at update 300 preserves the optimizer state and its continuous learning-rate schedule.

For the data-first methods, the base networks fit concentration and reconstructed velocity for 189 updates with fixed material coefficients. Another 111 updates train both fields and material coefficients with observation weight 0.01 and physics weights 1. The two correction fits start from exactly the same base at update 300. For 100 updates each, two additive correction networks and the material coefficients are trainable. The observation weight in these two fits is 1 or 100, with physics weights 1 in both. All methods use field-value supervision and two-point quadrature for observed concentration bins.

The archived FNO + TTT coefficient estimates were obtained on the original 20 × 13 inputs and include 150 earlier TTT updates, accounted for separately. Center starts use eight coefficients set to 0.5. The HTML shows updates 0, 300 and 400 on the material's own observed concentration interval. Each reported correction pipeline includes its shareable stage-1 cost. For the wall time of the full study, that shared fit is counted once.

With the paired input data, original split index and archived FNO + TTT estimates available, run from the repository root:

```powershell
python -m one_current.clean_gaussian.fine_cv_pinn
python one_current/clean_gaussian/report.py --fine-cv-only
```

### Paired network-width comparison

The wider concentration and velocity networks have layer sizes 3 → 44 → 47 → 46 → 1. Their four affine layers contain 176, 2,115, 2,208 and 47 weights and biases, respectively, or 4,546 per network. The 3 → 32 → 32 → 32 → 1 baseline has 2,273 per network. The additive correction networks use the widths of their corresponding base networks. The eight material coefficients are separate. Joint training and the correction phase optimize 9,100 parameters per material in the wider model, including those eight coefficients.

The two widths use the same eight materials, observations, current selections, material starts, update budgets and random seeds. Each width has its own randomly initialized field weights. For each width, the two correction weights branch from identical saved parameters at update 300. The HTML compares both widths on each material and its own observed concentration range. The summary and material-level CSVs are `fine_cv_width_accuracy_cost.csv` and `fine_cv_width_materials.csv`. To reproduce this comparison after the baseline experiment:

```powershell
python -m one_current.clean_gaussian.fine_cv_pinn --double-parameters
python one_current/clean_gaussian/report.py --fine-cv-width-only
```

### Comparing 400 and 500 updates with the wider networks

Both budgets use 4,546 parameters per concentration or velocity network on the same eight materials, with matched initial field weights, material coefficients, observations and current selections. Each standard fit applies joint Adam training throughout and scales its cosine learning-rate schedule to the full budget. Each data-first fit spends approximately 47.2% of the budget fitting the fields, 27.8% jointly fitting the fields and properties, and 25% fitting the additive corrections and properties. These phases take 189, 111 and 100 updates in the original run, or 236, 139 and 125 updates in the longer run. Within each budget, the two correction weights share the base checkpoint and its fitted fields. The 500-update fits train from the initial state with their own schedules.

The paired CSVs and HTML compare the initialization, end of the first 75% of updates, and final fits on each material's observed concentration interval. Each budget counts fresh PINN updates, with the earlier 150 TTT updates listed separately for the warm start. To run the longer budget and refresh the comparison:

```powershell
python -m one_current.clean_gaussian.fine_cv_pinn --double-parameters --updates 500
python one_current/clean_gaussian/report.py --fine-cv-budget-only
```

### Expanded 300-material test at 500 updates

The expanded cohort uses the same 300 held-out material IDs and current selections as the 290 × 151 derivative-free study. Each material contributes 24 endpoints across clean and Gaussian-noisy observations, one and three currents, center and FNO + TTT starts, and three PINN methods. The standard fit uses 500 joint updates. The two data-first fits share the 236-update field prefit and 139-update joint fit, then each uses 125 correction updates with an observation weight of 1 or 100. All use the wider networks with 4,546 parameters per field. Velocity targets come from the selected domain's observed concentration.

The runner imports the matching 500-update checkpoints from the eight-material pilot and trains the other 292 materials. The cohort totals 7,200 endpoints, including 192 imported pilot endpoints. The matched 400-versus-500 update comparison covers the original eight materials. Property errors throughout use each material's concentration interval for the selected domain and currents.

The expanded run used single-material GPU fits throughout. It began with separate CUDA graphs for each fit and then reused matching graphs across fits after a numerical equivalence check. The material CSV records the execution mode for each stage. The timing comparison and field checks are in `fine_cv_double_500_300_results/acceleration_validation.json` and `fine_cv_double_500_300_results/raw_field_validation.json`.

```powershell
python -m one_current.clean_gaussian.fine_cv_pinn --double-parameters --updates 500 --materials 300 --reuse-graphs
python one_current/clean_gaussian/report.py --fine-cv-300-only
```

### Data-first correction with observation weight 0.01

The complete comparison covers clean observations on 300 materials, both starts, and both current counts. Each fit reuses the saved 375-update data-first fit and the exact additive-network initialization used for weights 1 and 100. The correction stage runs 125 new Adam updates. Its loss multiplies the sum of normalized concentration and reconstructed-velocity losses by 0.01. The salt, volume, and boundary residuals each have weight 1. The base fields and their scaling constants are frozen. Each pipeline uses 500 updates, with 125 newly executed for this comparison. The Gaussian-noisy runs stopped partway through the cohort.

The paired report compares all three weights on the same concentration interval for each material and current selection. It records the cost of the new correction separately from the cost of the full pipeline. To run this branch with the local 300-material base checkpoints and then rebuild the report:

```powershell
python -m one_current.clean_gaussian.fine_cv_correction --domains clean
python one_current/clean_gaussian/report.py --fine-cv-w001-only
```
