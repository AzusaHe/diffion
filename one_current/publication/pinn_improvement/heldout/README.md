# PINN comparison on the complete test split

The 389 test materials and the 8 validation materials in the pilot are disjoint. The complete cohort includes the original 300-material benchmark and 89 additional test materials. Each material has two input selections. Its first current also belongs to its three-current selection. Every fit uses the original, corrected-noisy 290 × 151 grid with valid-time masks. No spatial or temporal averaging is applied to the noisy input. The 1,160-cell clean simulation is averaged in groups of four cells for evaluation alone.

## Which methods were tested

| CSV label | Initial coefficients | Concentration field | Neural updates |
|---|---|---|---:|
| fno | Fixed coefficient-trained FNO prediction | None | 0 |
| weak | Integral fit initialized by the FNO | None | 0 |
| baseline | FNO | Standard | 500 |
| balance_joint | Integral fit | Standard | 500 |
| fno_diffusion | FNO | Diffusion profile and current-scaled neural correction | 500 |
| balance_diffusion | Integral fit | Diffusion profile and current-scaled neural correction | 500 |

The last three rows isolate two modifications and their combination. The current-scaled field without the diffusion profile remains a pilot-only control. The integral procedure estimates all eight normalized coefficients by bounded nonlinear least squares. It uses eight sine modes, 401 interpolation knots, a squared coefficient penalty of 0.000001 relative to the FNO start and at most 80 function evaluations. The trajectory mean is projected to one only for this initialization. The neural phase uses unmodified valid observations.

The neural field models each have 4,546 parameters and the material has 8 trainable logits. All 9,100 parameters are trained jointly. The concentration trial function changes in the last two methods. The velocity network, reconstructed-velocity input, loss weights, matched seeds, cosine schedule, 64 interior points per current per update and original nonlinear physical residuals are unchanged. No anchors or test-time training are used. The full protocol and source checksums are in [recorded_protocol.json](recorded_protocol.json).

## How to read the data

- [Per-material scores and coefficients](per_material.csv) has 4,668 rows. A single set of estimates from each current count and method contributes one row per material. The first 300 entries in the fixed test order are marked in the benchmark300 column. Test order starts at one. The two predictions before neural training are taken from the initial stage of fno_diffusion and balance_joint.
- [Summary](aggregate.csv) and [paired comparisons](paired.csv) distinguish all389, benchmark300 and additional89. These are overlapping summaries. Each material has equal weight. A win denotes a strictly smaller error for the candidate. Paired deltas use candidate minus reference. The 95% intervals for selected comparisons are percentile intervals for the median paired difference from 5,000 material resamples. These intervals describe sampling variation at fixed checkpoints and one noise realization.
- D_rel_L2_pct is the percentage relative L2 error. t_RMSE is absolute transference error and t_rel_L2_pct is supplementary. All curves are evaluated at 301 uniform points over the measured concentration interval clipped to the physical domain. The lo and hi columns are dimensionless. Multiply by 3 to obtain mol/L. Field errors in mM pool all valid frames and positions per material. Wall scores pool the outermost 29 bins on each side. The v_rmse_nd column is the absolute dimensionless velocity RMSE against the reconstructed target.
- [Matched intervals](common_summary.csv) scores both current selections on their shared interval for each material. [Individual paired scores](common_range.csv) retain the endpoints and spans.
- [Unused-current predictions](replay.csv) evaluate the one-current property estimates at two unused currents with the same 580-cell finite-volume solver. [Summary](replay_summary.csv) uses test389 and benchmark300. Reported material RMSE pools both unused trajectories before taking the square root. There are seven sources of curves including the true coefficients. All 5,446 trajectories are included. [Current direction](replay_direction.csv) counts each trajectory separately according to whether the current magnitude exceeded that in the input. The solver clips concentrations for evaluating the constitutive laws only. Bounds checks include internal states. This replay measures prediction at another current and does not use the trained neural fields.
- [Initializer calls](integral_calls.csv) contains two independent executions of the same start per material and current count, one per relevant PINN. The distinct estimates number 778. Repeated fits are checked for equality. Timing in seconds is incremental to a cached FNO prediction. total_s sums the initialization and synchronized neural training time including optimizer setup and intermediate snapshots. File operations, velocity reconstruction, offline FNO training, FNO inference and evaluation are excluded.
- The 600 original standard fits were rescored from archived field weights on the CPU. [Historical metadata](historical.json) describes these runs. Their GPU training times were recorded in a prior session. For a direct timing comparison, use additional89. The same-session experiment produced 2,512 new fits, including the 178 extra standard fits. The per-material CSV retains scores and estimates. Training creates local per-fit JSON records and weights.

## Reproduction

Run these commands from this directory. Training needs the external clean and corrected observations described in the [parent guide](../README.md), the cached FNO estimates and a CUDA GPU. The original 600 standard fits are already rescored in historical.csv. The optional rescore_historical.py rebuilds those scores only if the separate original checkpoints are present.

Training used Python 3.10.21, PyTorch 2.1.0, CUDA 12.1, NumPy 1.26.4 and SciPy 1.15.3 on an NVIDIA GeForce RTX 4090. The plots use Matplotlib. For the CPU replay use Numba 0.62.1 with NumPy 2.3.3.

```sh
python -B run_test.py
python -B audit.py --fields 389
python -B collect.py
python -B common_and_plots.py
python -B error_cost_figures.py
python -B replay_test.py --from-fits
python -B replay_direction.py
```

Training writes protocol.json separately from the archived recorded_protocol.json. For a strict provenance audit, regenerate the validation pilot first in the same environment and checkout as the new test fits. The two plot commands can use the distributed scores directly. To replay archived coefficients without rerunning training, omit the --from-fits argument. Replay still requires the observation files and the repository's finite-volume code.

The standard and modified fits have one shared test design. The methods were developed on eight validation materials, and the earlier benchmark had been examined before this extension. The results do not quantify uncertainty under independent noise realizations or experimental transfer.
