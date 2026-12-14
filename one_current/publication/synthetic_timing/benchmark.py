"""Time the original clean generator on one held-out material and one current."""

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path


HERE = Path(__file__).resolve().parent
MATERIAL_INDEX = HERE.parents[1] / "clean_gaussian/corrected_noisy_results/material_index.npz"
MATERIAL, INDEX = 226, 2
IOTA = 1.6209310254649913
# Original clean archive, concentration_nd[2, :83], little-endian float32 in C order.
FIELD_SHA256 = "95c615259891d7acbd7390d3abc9660add99e7d43cdeeebc8b3e69e0dfe405f7"


def campaign_timing(bundle):
    report = bundle / "provenance/clean_campaign_logs/deep_validation_report.json"
    record = json.loads(report.read_text(encoding="utf-8-sig"))["campaign"]
    # The historical Windows timestamps carry seven fractional digits.
    def timestamp(key):
        return datetime.fromisoformat(re.sub(r"(\.\d{6})\d+", r"\1", record[key]))

    end = timestamp("finished_utc")
    start = timestamp("started_utc")
    seconds = (end - start).total_seconds()
    count = record["current_count"]
    print(f"Historical batch: {seconds:.2f} s for {count} cases "
          f"on {record['workers_per_batch']} workers ({seconds/count:.6f} s/case)")


def check_bundle(bundle, generator, cfg, row, np):
    """Cross-check the portable inputs against the full historical data, if supplied."""
    campaign_timing(bundle)
    batch = bundle / "data/clean/synthetic_batch_10h_batch_02_0200_0399"
    manifest = json.loads((batch / "run_config.json").read_text(encoding="utf-8-sig"))
    if json.loads(json.dumps(cfg.content_configuration())) != manifest["content_configuration"]:
        raise ValueError("Generator configuration differs from the recorded campaign.")
    csv_row = next(generator.iter_transport_parameter_rows(
        bundle / "data/source/hopsy_samples2.csv", start_row=MATERIAL, n_rows=1))
    if csv_row != row:
        raise ValueError("Material bank row differs from the indexed coefficients.")
    with np.load(batch / f"samples/material_{MATERIAL:06d}.npz", allow_pickle=False) as ref:
        np.testing.assert_equal(ref["material_sample_id"].item(), MATERIAL)
        np.testing.assert_allclose(ref["iota"][INDEX], IOTA, rtol=1e-12)
        np.testing.assert_equal(ref["stored_time_count"][INDEX], 83)
        return ref["concentration_nd"][INDEX, :83]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, help="Also verify against latest_synthetic_ml")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(HERE / "generator"))
    import batch_synthetic_generation as generator
    import numpy as np

    cfg = generator.BatchGenerationConfig(
        n_cells=1160, global_seed=242, max_time_s=36000, check_interval_s=240,
        observation_interval_s=240, method="BDF", rtol=1e-7, atol=1e-9,
        concentration_stop_nd=1e-4, event_time_tolerance_s=1e-6,
    )
    with np.load(MATERIAL_INDEX, allow_pickle=False) as data:
        ix, = np.flatnonzero(data["ids"] == MATERIAL)
        np.testing.assert_equal(data["chosen"][ix, 0], INDEX)
        theta = data["theta"][ix].tolist()
        row = generator.TransportParameterRow(MATERIAL, tuple(theta[:4]), tuple(theta[4:]))
    expected = check_bundle(args.bundle, generator, cfg, row, np) if args.bundle else None
    _, bank = generator.build_material_current_bank(row, cfg)
    case = bank.cases[INDEX]
    np.testing.assert_allclose(case.iota, IOTA, rtol=1e-12)

    stop = cfg.steady_state_config()
    times = cfg.time_seconds()
    durations = []
    for trial in range(args.repeats):
        start = time.perf_counter()
        result = generator.solve_until_steady(
            case.problem, config=stop, max_time_s=cfg.max_time_s,
            observation_times_s=times, method=cfg.method, rtol=cfg.rtol, atol=cfg.atol)
        elapsed = time.perf_counter() - start
        durations.append(elapsed)
        np.testing.assert_equal(result.status, "steady")
        np.testing.assert_equal(result.nfev, 547)
        field = result.concentration_nd.T.astype("<f4")
        np.testing.assert_equal(field.shape, (83, 1160))
        if expected is not None:
            np.testing.assert_array_equal(field, expected)
        if hashlib.sha256(field.tobytes(order="C")).hexdigest() != FIELD_SHA256:
            raise ValueError("Concentration digest differs from the original clean trajectory.")
        print(f"Trial {trial + 1}: {elapsed:.9f} s, reference check passed")
    print(f"Median of this process: {statistics.median(durations):.6f} s")


if __name__ == "__main__":
    main()
