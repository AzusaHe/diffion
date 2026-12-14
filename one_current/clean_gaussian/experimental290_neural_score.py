"""Score frozen neural and PINN transport coefficients with the shared CPU forward solver."""
import json
import os

import numpy as np

from .experimental290_forward import RESULTS, atomic_json, score_theta


METHOD_KEYS = {"FNO": "fno", "CNN-MLP": "cnn_mlp", "Standard PINN": "standard_pinn"}


def score_rows():
    # Keep Windows cache filenames short and avoid old standalone module paths.
    os.environ.setdefault("NUMBA_CACHE_DIR", str(RESULTS.parents[2] / "tmp" / "exp_neural"))
    results = json.loads((RESULTS / "neural_results.json").read_text(encoding="utf-8"))
    failures = []
    seen = set()
    for row in results["rows"]:
        case_id = row["case_id"]
        key = f"{METHOD_KEYS[row['method']]}_{row['seed']}"
        if (case_id, key) in seen:
            raise ValueError(f"Duplicate result for {case_id} and {key}")
        seen.add((case_id, key))
        try:
            score = score_theta(case_id, row["theta"], key)
        except FloatingPointError as exc:
            failures.append(dict(case_id=case_id, method_key=key, error=str(exc)))
            continue
        if score["input_sha256"] != row["input_sha256"]:
            raise ValueError(f"Inputs changed between inference and validation for {case_id}")
        profile = RESULTS / score["profile"]
        with np.load(profile, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["theta"], row["theta"])
            delta = data["prediction_m"] - data["observed_m"]
            assert np.isfinite(data["prediction_m"]).all() and np.isfinite(delta).sum() == score["n_measured"]
            np.testing.assert_allclose(np.sqrt(np.nanmean(delta**2)), score["fit_rmse_m"], rtol=1e-12, atol=1e-14)
        print(case_id, key, f"{score['fit_rmse_m']:.5f} M", flush=True)
    if failures:
        atomic_json(RESULTS / "neural_forward_failures.json", failures)
        raise RuntimeError(f"{len(failures)} common forward validations failed; see neural_forward_failures.json")


if __name__ == "__main__":
    score_rows()
