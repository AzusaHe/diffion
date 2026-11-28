# Test-time training at 290 × 151

The starting networks are the seed-0 supervised FNO and CNN-MLP checkpoints in `../trained_models/grid_290x151/`. Every material receives an independent copy of all trainable parameters. Each copy takes 150 AdamW steps with fixed learning rate, weight decay 0.01, betas (0.9, 0.999) and epsilon 1e-8. Its objective is the squared finite-volume concentration-conservation residual from `../learn.py`. Adaptation uses the material's observed concentrations, times, masks, current densities and reconstructed velocities. The time-derivative RMS used by the residual comes from the 1,402 training materials.

The corrected noisy inputs use the supplied 290 × 151 grid directly. The clean inputs use the same archived 290 × 151 observations as their supervised checkpoints. Each domain, architecture and current count selects its own learning rate from 0.00001, 0.0001 and 0.001 using the first 100 validation materials. The selection score is median material-level log-diffusivity MSE over 201 points spanning each material's observed concentration interval intersected with [0, 2]. The zero-step score in `validation_sweep.csv` documents how the supervised checkpoint performed on the same validation criterion. All candidate-rate fits start from fresh copies of the same checkpoint. Held-out coefficients are used for scoring after adaptation.

Run from the repository root using the same PyTorch environment as supervised training. The four commands below generate the six adapted conditions and their paired tables.

```powershell
$bench = "one_current/clean_gaussian"
python "$bench/ttt_290.py" --domain gaussian_noisy --arch fno --currents 1 3 --chunk 32
python "$bench/ttt_290.py" --domain clean --arch fno --currents 1 3 --chunk 32
python "$bench/ttt_290.py" --domain gaussian_noisy --arch conv_mlp --currents 1 3 --chunk 32
python "$bench/ttt_290_score.py"
```

Each NPZ stores the original and adapted eight normalized coefficients (`theta0`, `theta`), the measured concentration bounds (`lo`, `hi`), material IDs and residuals. Each JSON records the selected rate, all validation scores, checkpoint and source digests, and synchronized adaptation times. The jobs ran on a shared RTX 4090, and some overlapped other benchmark training. Timings reflect that load. CPU/GPU feature construction and baseline verification time are reported separately. The test uses all 389 original held-out materials, and its first 300 match the PINN cohort. The one-current input uses the first selected current of the three-current input.

`accuracy_cost.csv` reports both cohort sizes. D error is relative L₂ in percent and t₊ error is absolute RMSE, each evaluated over 301 evenly spaced points on the relevant observed interval. The difference of medians and the median of paired changes are separate columns. Negative values indicate lower error after TTT. `paired_materials.csv` contains the before/after results for each material, and `validation_sweep.csv` gives the validation-selection evidence.
