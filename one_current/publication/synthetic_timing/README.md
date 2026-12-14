# Single-current synthetic generation time

One clean forward solve took **3.515 s** at the median of three serial trials
([raw measurements](timings.csv)). The test used material 226 and zero-based
current index 2 (8.089424 A/m²). The trajectory contains 83 recorded frames,
the lower median frame count among the 300 matched one-current test materials.
The three measurements describe repeatability on that case. They do not
estimate the distribution across materials.

The timed call was `solve_until_steady` on the original 1,160-cell grid using
SciPy BDF, relative tolerance 10⁻⁷ and absolute tolerance 10⁻⁹. The generator
samples every 240 s for up to 10 simulated hours. Timing excludes loading,
case preparation, writing, noise generation, grid conversion and inverse
fitting. The first measurement ran in one Python process and the other two
ran in a second process. CPU threading was limited to one per BLAS library.

The original clean campaign took **7,320.10 s** to process 2,000 materials
with eight currents each on 29 workers. Dividing elapsed time by 16,000 gives
**0.458 s per attempted trajectory** at batch throughput, including early
stops and censored cases. A single solve does not benefit from that concurrency.
The campaign totals come from the generator bundle's
`provenance/clean_campaign_logs/deep_validation_report.json`.

## Reproduce

The [generator](generator/) folder contains five unchanged source modules
from `latest_synthetic_ml/src`. The timing script reads material 226's eight
coefficients and current index from the repository's
[material index](../../clean_gaussian/corrected_noisy_results/material_index.npz).
The solver uses clean initial conditions and zero observation noise.
The timing environment used Python 3.10.21, NumPy 1.26.4 and SciPy 1.15.3.
From this directory run the following commands.

```sh
python -B benchmark.py --repeats 1
python -B benchmark.py --repeats 2
```

Each run checks the dimensionless current (1.6209310254649913), steady status,
547 function evaluations and the SHA-256 digest of all 83 × 1,160 concentrations.
The reference digest came from the original clean archive's
`concentration_nd[2, :83]` in row-major little-endian float32 format.
Different library versions may change solver steps or floating-point rounding.
The script writes only to the console and leaves the recorded measurements intact.

Optionally, use the external generator bundle to verify the campaign log,
original numerical settings, source coefficient CSV and every stored
concentration against the simulated field. If that bundle sits beside the
repository, run the following command from this directory.

```sh
python -B benchmark.py --repeats 1 --bundle ../../../../latest_synthetic_ml
```
