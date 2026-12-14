# Center and FNO starts for the zero-penalty hybrid

[Interactive comparison](comparison.html) · [All 389 test materials](error_bars_389.png) · [Intervals](intervals.csv) · [Per-material scores](per_material.csv) · [Run settings](protocol.json)

![Matched 300-material errors and computation time](error_bars_300.png)

The first 300 test materials match the paper. The 389-material view includes those same 300. We used one selected current per material and the native corrected Gaussian observations at 290 × 151. Both runs initialize the field with the same projection of the measured concentrations. Only the eight initial transport coefficients change. The center sets them to 0.5. The FNO start uses the cached seed-0 prediction. Both use 26 spatial features, a maximum of 20 Gauss–Newton steps and zero starting-point penalty.

Every fit converged. The FNO rerun reproduced all archived coefficients. Across the 389 pairs, the maximum absolute difference in a fitted normalized coefficient between starts was 4.54 × 10⁻⁷ or less. On the matched 300 materials the FNO saved time on 264 fits and took fewer steps on 239. Fit times exclude loading, scoring and FNO inference.

## Reading the uncertainty

Dots mark medians. Thin capped bars show the 10th to 90th percentiles across materials. Thick bars show the 2.5th to 97.5th percentiles of 5,000 bootstrap medians. Each draw resamples material IDs with replacement, retaining both starts together. We reset the random seed to 236 for each cohort. Both starts were timed once per material with alternating order and six single-threaded CPU workers. The intervals describe variability across materials under these conditions. They do not measure repeatability of a single timing or variation across trained FNO seeds.

The `center_minus_fno` rows in [intervals.csv](intervals.csv) summarize within-material differences. A positive time difference means the FNO start was faster. The median paired saving of 7.41 ms and the difference between the two group medians of 65.10 and 49.32 ms answer different questions. The bootstrap intervals for median step counts collapse to 7 for center and 6 for FNO in both cohorts.

## Reproduce

From this directory, use Python with NumPy and Matplotlib to rebuild the figures, intervals and standalone HTML from saved results. Open the HTML locally to switch cohorts.

```sh
python ../compare_starts_report.py
```

To repeat the fits, use the [external observations and solver environment](../../README.md). The following commands replace the paired results and regenerate the report. Timing depends on hardware and concurrent workloads.

```sh
python ../compare_starts.py
python ../compare_starts_report.py
```
