"""Common experimental concentration scoring on the original CP pixels and scan times."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import hashlib
import io
import json
import time

import numpy as np


HERE = Path(__file__).resolve().parent
INPUTS = HERE / "experimental290_inputs"
RESULTS = HERE / "experimental290_results"
BINS = 290
CONCENTRATION_M = 3.0


@dataclass
class Experiment:
    case_id: str
    signature: str
    initial: np.ndarray
    current: float
    tau: np.ndarray
    t_s: np.ndarray
    x: np.ndarray
    observed: np.ndarray
    finite: np.ndarray
    left: np.ndarray
    fraction: np.ndarray


@lru_cache(maxsize=8)
def load_experiment(case_id):
    raw = (INPUTS / (case_id + ".npz")).read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        if archive["case_id"].item() != case_id:
            raise ValueError(f"Experimental case ID mismatch in {case_id}")
        initial, tau, times, x, observed = (
            archive[k].astype(float) for k in ("c_initial", "native_tau", "native_t_s", "native_x_nd", "native_c_nd"))
        current = float(archive["iota"].item())
    if (initial.shape != (BINS,) or not np.isfinite(initial).all() or tau[0] != 0
            or np.any(np.diff(tau) <= 0) or np.any(np.diff(x) <= 0) or observed.shape != (len(tau), len(x))):
        raise ValueError(f"Invalid experimental data for {case_id}")
    tau, times, observed = tau[1:], times[1:], observed[1:]
    finite = np.isfinite(observed)
    cell_index = x * BINS - 0.5
    if not finite.any() or np.any(cell_index < 0) or np.any(cell_index > BINS-1):
        raise ValueError(f"Invalid native scoring sites for {case_id}")
    left = np.minimum(np.floor(cell_index).astype(int), BINS-2)
    return Experiment(case_id, hashlib.sha256(raw).hexdigest(), initial, current, tau, times, x, observed,
                      finite, left, cell_index-left)


def validate_theta(theta):
    value = np.asarray(theta, dtype=np.float64)
    if value.shape != (8,) or not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
        raise ValueError("Expected eight finite normalized Bernstein coefficients in [0, 1]")
    return value


@lru_cache(maxsize=1)
def midpoint_kernel():
    from numba import njit
    from .physics_fv import face_terms, update

    @njit(cache=True, nogil=True, error_model="numpy")
    def forward(theta, current, times, initial):
        c = np.repeat(initial, 2)
        out = np.empty((len(times), len(initial)), dtype=np.float64)
        previous = 0.
        for k in range(len(times)):
            while times[k] - previous > 1.e-11:
                dt = min(times[k] - previous, min(0.008, 0.00025 + previous*0.18))
                a, b = face_terms(c, theta, current)
                mid = update(c, a, b, current, dt/2, 1.)
                a, b = face_terms(mid, theta, current)
                c = update(c, a, b, current, dt, 0.5)
                previous += dt
            for j in range(len(initial)):
                out[k,j] = 0.5*(c[2*j]+c[2*j+1])
        return out
    return forward


def midpoint_prediction(case, theta):
    bins = midpoint_kernel()(theta, case.current, case.tau, case.initial)
    return bins[:, case.left]*(1-case.fraction) + bins[:, case.left+1]*case.fraction


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def score_theta(case_id, theta, method_key=None):
    """Evaluate a complete finite-volume trajectory for the supplied property curves. Excludes t=0."""
    case = load_experiment(case_id)
    theta = validate_theta(theta)
    # Charge first-time CPU compilation to setup, not to every validation.
    kernel = midpoint_kernel()
    if not kernel.signatures:
        kernel(theta, case.current, np.array([min(float(case.tau[0]), .00025)]), case.initial)
    start = time.perf_counter()
    pred = midpoint_prediction(case, theta)
    if pred.shape != case.observed.shape or not np.isfinite(pred).all():
        raise FloatingPointError(f"Incomplete common forward solve for {case_id}")
    delta = CONCENTRATION_M * (pred[case.finite] - case.observed[case.finite])
    elapsed = time.perf_counter() - start
    result = dict(fit_rmse_m=float(np.sqrt(np.mean(delta**2))), mae_m=float(np.mean(np.abs(delta))),
                  evaluation_s=elapsed, n_measured=int(case.finite.sum()), positive_scans=len(case.tau),
                  input_sha256=case.signature, theta=theta.tolist())
    if method_key is not None:
        dest = RESULTS / "forward_profiles" / f"{case_id}__{method_key}.npz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(temp, prediction_m=pred*CONCENTRATION_M, observed_m=case.observed*CONCENTRATION_M,
                            measured_positions_nd=case.x, times_s=case.t_s, theta=theta, fit_rmse_m=result["fit_rmse_m"])
        temp.replace(dest)
        result["profile"] = dest.relative_to(RESULTS).as_posix()
        atomic_json(dest.with_suffix(".json"),result)
    return result
