"""Per-material transference-number metrics on the benchmark scoring grid."""
import numpy as np


def relative_t_error(t_rmse, truth, lo, hi):
    """Return 100 × RMSE / RMS(true t₊), on each material's observed interval."""
    rmse, coefficients, lower, upper = (
        np.asarray(value, dtype=np.float64) for value in (t_rmse, truth, lo, hi)
    )
    if rmse.ndim != 1 or coefficients.shape != (rmse.size, 8) or lower.shape != rmse.shape or upper.shape != rmse.shape:
        raise ValueError("Expected one RMSE, eight truth coefficients and one observed interval per material")
    lower, upper = np.maximum(lower, 0.0), np.minimum(upper, 2.0)
    if not np.all(np.isfinite(rmse) & (rmse >= 0) & np.isfinite(lower) & np.isfinite(upper) & (upper > lower)):
        raise ValueError("Invalid per-material RMSE or concentration interval")
    u = np.linspace(lower / 2, upper / 2, 301, axis=1)
    basis = np.stack(((1 - u)**3, 3*u*(1 - u)**2, 3*u**2*(1 - u), u**3), axis=2)
    t_true = np.einsum("ntk,nk->nt", basis, -0.25 + 1.25 * coefficients[:, 4:])
    rms_true = np.sqrt(np.mean(t_true**2, axis=1))
    if not np.all(np.isfinite(rms_true) & (rms_true > 0)):
        raise ValueError("Relative t₊ error requires a finite, nonzero true curve norm")
    return 100 * rmse / rms_true
