"""Replay the binned 1,000-update PINNs on the directly supplied corrected Gaussian grids."""
import argparse
import os

import numpy as np
import torch

from corrected_pinn_inputs import DOMAIN, RESULTS, STARTS, load_corrected, seed_field, start_record
from corrected_grid_inputs import digest_file
from equal_budget_binned import METHODS, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--currents", nargs="+", type=int, choices=(1, 3), default=(1, 3))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--starts", nargs="+", choices=("center", "fno_ttt"), default=("center", "fno_ttt"))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    os.environ.setdefault("DIFFION_PINN_GRAPHS", "1")
    destination = RESULTS / "equal_budget_results"
    destination.mkdir(exist_ok=True, parents=True)
    for start in args.starts:
        for count in args.currents:
            for method in args.methods:
                if "correction" in method and start == "center":
                    continue
                ids, picks, currents, times, field, info = load_corrected(count, 40 if method == "fine" else 20)
                info = dict(info, currents=count, method=method, initialization_grid=[])
                if start == "fno_ttt":
                    theta, updates, sha = start_record(ids, count)
                    info.update(initialization_grid=[20, 13], start_sha256=sha,
                                start_path=(STARTS / f"{DOMAIN}__{count}__fno_ttt.npz").relative_to(RESULTS.parent).as_posix())
                else:
                    theta, updates = np.full((len(ids), 8), .5), np.zeros(len(ids), dtype=int)
                seed = None
                if method.startswith("solver_correction"):
                    seed = seed_field(ids, count)
                    info["seedfield_sha256"] = digest_file(STARTS / f"{DOMAIN}__{count}__seedfield.npz")
                arms = ("control",) if method == "standard_c" or method.startswith("staged_c_") else ("control", "slopes")
                for arm in arms:
                    fit(DOMAIN, count, method, start, arm, (ids, picks, currents, times, field, theta),
                        args.device, destination=destination, provenance=info, start_updates=updates, seedfield=seed)


if __name__ == "__main__":
    main()
