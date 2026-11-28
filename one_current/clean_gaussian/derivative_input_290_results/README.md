# Derivative inputs to the 290 × 151 inverse models

This study applies the input-conditioning experiment from Goel et al., *PDEInvBench*, §6.2 and Figure 3, to electrolyte transport. Figure 18 in that paper also tests sensitivity to corrupted observations. Here the clean and corrected-noisy models are trained and tested within their own domains.

Each ablation compares to the existing 290 × 151 FNO or CNN-MLP with the same initial network weights, currents, seed, split and optimizer schedule. There are 1,402 training, 156 validation and 389 test materials. The 300-material summaries select the first 300 test materials in the original split for comparison with PINN refinement.

## Inputs

The original normalized concentration, reconstructed velocity, valid-observation mask, time, current and coordinate channels enter the models as before. Four additional maps for each current come from the observations.

| Map | Computation in dimensionless coordinates |
|---|---|
| ∂c/∂τ | Three-point nonuniform first derivative across valid measurement times. One-sided secants at the first and last valid times. A single valid frame gives zero temporal derivative. |
| ∂c/∂x | Centered finite differences with second-order one-sided differences at the two spatial boundaries. |
| ∂²c/∂x² | Three-point centered second differences with four-point one-sided boundary differences. |
| ∂v/∂x | The same first spatial derivative applied to velocity reconstructed from the observed c, selected current, valid frames and actual times with the existing benchmark routine. |

The spatial cell spacing is 1/290. Invalid frames have zero derivative features. Each channel and current is divided by its RMS over valid training bin-frames for that domain. The corrected noisy measurements enter directly from the supplied 290 × 151 grid. For clean, the input is the exact 290 × 151 concentration archive used by the original clean baseline. Derivatives add input channels only. The scalar loss remains the mean squared error of the eight normalized coefficients.

## Model and training

The FNO applies a bias-free 1 × 1 projection of the new maps into its original 11-channel lift. The additive projection introduces 44 weights at one current and 132 weights at three currents, giving 65,785 and 65,983 real parameters. The CNN-MLP applies a bias-free 3 × 3 derivative convolution into the three channels of its first strided convolution. Currents share this derivative kernel. The added 108 weights give 24,107 and 67,867 total parameters. The later passes share the existing baseline convolution. Both derivative projections start at zero, so the initialized models reproduce their original outputs even with derivatives supplied.

Training uses seeds 0, 1 and 2, the original batches of 64, and 100 epochs of 22 AdamW steps. Each seed initializes the original model before the derivative projection is created. The shuffle generator starts at seed + 1. AdamW starts at 0.001 with 0.01 weight decay, betas (0.9, 0.999), epsilon 1e-8, and a cosine decay to zero after 2,200 updates. The minimum validation coefficient MSE selects the checkpoint. The epoch curves evaluate frozen states from that fit, with test scores calculated after selection. CUDA uses float32 with TF32 disabled. The input-transfer mode is recorded per run; durations are wall measurements under the concurrent workload.

## Reproduction

From the benchmark directory use the environment and raw input layout documented in the benchmark README.

```powershell
python derivative_input_290.py --prepare-only
python derivative_input_290.py
python derivative_input_290.py --time-eval-pairs
```

`--stream` copies only the selected rows to the GPU when a full input tensor exceeds available GPU memory. Seeds, architectures, domains and current protocols can be run separately. Completed results can be resumed with the same command.

Each `seedN/DOMAIN__K__MODEL.npz` stores the test material IDs, coefficient predictions and observed concentration bounds. Its JSON records the source and baseline fingerprints, RMS normalization, matched baseline and derivative scores, cohort sizes, parameter counts and timing. Each matching `checkpoints/seedN/DOMAIN__K__MODEL/` folder stores the selected model state, validation history and the 100 train, validation and test epoch losses. Use the `DerivativeFNO` and `DerivativeConvMLP` classes in `derivative_input_290.py` to load these weights.

The repository contains the predictions, weight fingerprints, epoch curves and timing records. Training produces the local `best.pt` weights for use on new materials.

For new materials, supply `inference_features(c, tau, mask, iota, run_json)` with PyTorch tensors in dimensionless units. Their respective shapes are `[batch,K,151,290]`, `[batch,K,151]`, `[batch,K,151]` and `[batch,K]`. The mask is Boolean and missing concentrations are NaN. The routine reconstructs velocity and derivatives directly and reuses the stored training normalization. After loading the selected checkpoint and calling `model.eval()`, `model(features).sigmoid()` gives eight normalized Bernstein coefficients per material.

`accuracy_cost.csv` contains matched baseline, derivative and center metrics on 300 and 389 held-out materials. The center prediction has all eight normalized coefficients equal to 0.5. It is a fixed property reference; a supervised inverse model predicts each material in a single forward pass. Column names beginning with `paired_change` give the median of derivative minus baseline error across matched materials. Property errors use each current selection's own observed concentration interval, clipped to [0, 2].

The published inference timing replays each baseline and augmented model on the same 389 test materials. Only the held-out inputs are preloaded. The cost averages ten complete, synchronized passes in batches of 128, after warming up on 32 inputs. Input transfers are excluded. `test_s` and `baseline_test_s_same_protocol` are total seconds per complete 389-material pass. `test_s_at_fit` and `baseline_test_s_at_fit` preserve the measurements taken at the ends of the respective training runs.

`train_s` and `baseline_train_s` record each fit's optimizer and validation time. Device load and data transfer differed between the original and augmented runs. The four feature banks are shared across models and seeds. `feature_preparation_s` records the one-time cost per domain and current count. `epoch_evaluation_s` separately records replaying the 100 frozen augmented-model states to produce full-split loss curves.
