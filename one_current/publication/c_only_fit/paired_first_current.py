"""Score both concentration fits on the same first-current validation movie."""
import csv
import json
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
INDEX = HERE.parents[1] / "clean_gaussian/corrected_noisy_results/material_index.npz"
DATA = PROJECT / "latest_synthetic_ml/data"


def trajectories(mid, current_ids):
    filename = f"*/samples/material_{mid:06d}.npz"
    clean_path, = (DATA / "clean").glob(filename)
    noisy_path, = (DATA / "Corrected_noisy_data/290_151_noised").glob(filename)
    with np.load(clean_path) as z:
        assert int(z["material_sample_id"]) == mid
        clean = z["concentration_nd"][current_ids].reshape(3, 151, 290, 4).mean(-1, dtype=np.float64)
        mask = z["valid_time_mask"][current_ids].astype(bool)
        tau = z["tau"]
        iotas = z["iota"][current_ids]
    with np.load(noisy_path) as z:
        assert int(z["material_sample_id"]) == mid
        np.testing.assert_array_equal(z["noise_seed"], [20261124, 290, mid])
        np.testing.assert_array_equal(z["valid_time_mask"][current_ids], mask)
        np.testing.assert_array_equal(z["tau"], tau)
        np.testing.assert_array_equal(z["iota"][current_ids], iotas)
        noisy = z["concentration_nd"][current_ids].astype(np.float64)
    return clean, noisy, mask, tau, iotas


def quadrature_predictions(layers, mask, tau, iotas, k):
    x = (np.arange(290)[:, None] + 0.5 + np.array([[-1, 1]]) / (2 * np.sqrt(3))) / 290
    t = np.broadcast_to(tau, mask[:k].shape)[mask[:k]]
    currents = np.broadcast_to(iotas[:k, None], mask[:k].shape)[mask[:k]]
    sqrt_t = np.sqrt(t / t.max())
    coordinates = np.broadcast_arrays(2 * x.reshape(1, -1) - 1, 2 * sqrt_t[:, None] - 1, currents[:, None] / 5)
    activation = torch.from_numpy(np.stack(coordinates, axis=-1)).double()
    for w, b in layers[:-1]:
        activation = torch.tanh(activation @ w.double() + b.double())
    w, b = layers[-1]
    values = (activation @ w.double() + b.double()).reshape(len(t), 290, 2)
    return (1 + torch.from_numpy(sqrt_t)[:, None, None] * values).mean(-1).numpy()


def main():
    torch.set_num_threads(2)
    with np.load(INDEX) as index:
        selection = np.flatnonzero(index["split"] == "val")[:8]
        ids, choices = index["ids"][selection], index["chosen"][selection]
    all_rows = []
    all_differences = []
    for mid, chosen in zip(ids, choices):
        clean, noisy, mask, times, iotas = trajectories(mid, chosen)
        nfirst = int(mask[0].sum())
        for optimizer in ("Adam", "Adam+L-BFGS"):
            row = {
                "material_id": int(mid), "first_current_index": int(chosen[0]),
                "first_current_valid_frames": nfirst, "first_current_bins_scored": nfirst * 290,
                "optimizer": optimizer,
            }
            for k in (1, 3):
                name = f"material_{mid:06d}_{k}current"
                from_adam = optimizer == "Adam"
                filepath = HERE / "cases" / (name + (".pt" if from_adam else "_lbfgs.pt"))
                checkpoint = torch.load(filepath, map_location="cpu", weights_only=True)
                layers = checkpoint["weights"][2000] if from_adam else checkpoint["weights"]
                datafile = HERE / ("cases" if from_adam else "lbfgs_cases") / (name + ".csv")
                with datafile.open(newline="", encoding="utf-8") as handle:
                    record, = [r for r in csv.DictReader(handle) if not from_adam or int(r["step"]) == 2000]
                assert int(record["material_id"]) == mid and int(record["currents"]) == k
                np.testing.assert_array_equal(json.loads(record["valid_frames"]), mask[:k].sum(1))
                assert int(record["n_bins_scored"]) == mask[:k].sum() * 290
                pred = quadrature_predictions(layers, mask, times, iotas, k)
                for label, target in (("noisy", noisy), ("clean", clean)):
                    err = (pred - target[:k][mask[:k]]) ** 2
                    row[f"{label}_{k}current_fit_rmse_mM"] = float(3000 * np.sqrt(err[:nfirst].mean()))
                    regions = {"": err, "_wall": np.concatenate((err[:, :29], err[:, -29:]), axis=1),
                               "_interior": err[:, 29:-29]}
                    for region, squared in regions.items():
                        value = 3000 * np.sqrt(squared.mean())
                        delta = abs(value - float(record[f"{label}{region}_rmse_mM"]))
                        all_differences.append(delta)
                        assert delta < 0.002, (mid, k, optimizer, label, region, delta)
            all_rows.append(row)
    assert len(all_rows) == 16
    destination = HERE / "paired_first_current.csv"
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    temporary.replace(destination)
    print("Largest full-grid CPU vs archived endpoint discrepancy (mM):", max(all_differences))
    for opt in ("Adam", "Adam+L-BFGS"):
        rows = [r for r in all_rows if r["optimizer"] == opt]
        for label in ("noisy", "clean"):
            vals = np.array([[r[f"{label}_{k}current_fit_rmse_mM"] for k in (1, 3)] for r in rows])
            print(opt, label, "paired first-current RMSE (mM)", np.median(vals, axis=0), "single lower", int((vals[:, 0] < vals[:, 1]).sum()))


if __name__ == "__main__":
    main()
