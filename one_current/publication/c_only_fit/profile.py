"""Illustrate the three-current fit at each trajectory's last valid scan."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

from fit import CASES, HERE, engine, load_observations, native


def main():
    with (HERE / "measurements.csv").open(newline="", encoding="utf-8") as handle:
        endpoints = [row for row in csv.DictReader(handle)
                     if row["currents"] == "3" and row["step"] == "2000" and row["optimizer"] == "Adam"]
    assert len(endpoints) == 8
    # The lower of the two middle-ranked fits makes selection reproducible for an even cohort.
    selected = sorted(endpoints, key=lambda row: (float(row["noisy_rmse_mM"]), int(row["material_id"])))[3]
    mid = int(selected["material_id"])
    with np.load(native.INDEX) as index:
        row, = np.flatnonzero(index["ids"] == mid)
        assert index["split"][row] == "val"
        chosen, currents = index["chosen"][row], index["iota"][row]
    values, (mask, tau, _), _ = load_observations(mid, chosen, currents)
    final = np.array([np.flatnonzero(valid)[-1] for valid in mask])
    last = tau[final]
    with np.load(native.source_files("gaussian_noisy")[mid]) as archive:
        hours = archive["time_s"][final] / 3600
    state = {"times": torch.as_tensor(last[:, None], dtype=torch.float64),
             "iotas": torch.as_tensor(currents, dtype=torch.float64),
             "tmax": torch.as_tensor(last.max(), dtype=torch.float64)}
    loss = engine.Losses("cv", torch.float64, "cpu", obs=engine.ObsGrid(np.arange(len(tau)), 290, 2))
    stem = CASES / f"material_{mid:06d}_3current"
    adam = torch.load(stem.with_suffix(".pt"), map_location="cpu", weights_only=True)["weights"][2000]
    refined = torch.load(stem.with_name(stem.name + "_lbfgs.pt"), map_location="cpu", weights_only=True)["weights"]
    predictions = []
    with torch.no_grad():
        for layers in (adam, refined):
            weights = [(w.double(), b.double()) for w, b in layers]
            predictions.append(loss.c_observations({"c": weights}, state).numpy()[:, 0, :])
    clean = values["clean"][np.arange(3), final]
    noisy = values["gaussian_noisy"][np.arange(3), final]
    x = (0.5 + np.arange(290)) / 290
    fig, ax = plt.subplots(2, 3, figsize=(12.3, 6.3), sharex=True, sharey="row")
    ink, teal, orange, grey = "#222f35", "#08736d", "#b65923", "#8a969a"
    methods = [("Adam", predictions[0], orange, "--"), ("Adam + L-BFGS", predictions[1], teal, "-")]
    for j in range(3):
        top, bottom = ax[:, j]
        top.set_title(f"ι = {currents[j]:.2f}   ·   {hours[j]:.2f} h", ha="left", loc="left", fontsize=12)
        top.plot(x, 3 * noisy[j], ".", color=grey, ms=2.2, alpha=.7)
        top.plot(x, 3 * clean[j], color=ink, lw=2.4)
        for _, predicted, color, style in methods:
            top.plot(x, 3 * predicted[j], style, color=color, lw=1.6)
            bottom.plot(x, 3000 * (predicted[j] - clean[j]), style, color=color, lw=1.6)
        bottom.axhline(0, color=ink, lw=.6)
        bottom.set_xlabel("Normalized position (x/L)")
        for axis in (top, bottom):
            axis.set_xlim(0, 1)
            axis.tick_params(labelsize=9)
            axis.grid(axis="y", color="#e4e9e8", linewidth=.7)
            axis.spines[["top", "right"]].set_visible(False)
    ax[0, 0].set_ylabel("Concentration (mol/L)")
    ax[1, 0].set_ylabel("Prediction − clean (mM)")
    fig.subplots_adjust(top=.77, bottom=.16, left=.085, right=.98, wspace=.09, hspace=.22)
    fig.text(.05,.955,"How closely do the fitted profiles follow the clean field?", fontsize=19, weight="bold", color=ink)
    fig.text(.05,.905,f"Validation material {mid}  ·  Last valid scan for each current  ·  ι is the dimensionless applied current",
             fontsize=11, color=ink)
    fig.legend(handles=[Line2D([], [], color=grey, marker=".", ls="none", label="Noisy observation"),
                        Line2D([], [], color=ink, lw=2.4, label="Paired clean"),
                        *[Line2D([], [], color=c, ls=ls, lw=1.6, label=n) for n, _, c, ls in methods]],
               ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(.043,.883), fontsize=10)
    fig.text(.05,.044,"Material ranked 4th of 8 by final Adam RMSE. Lower panels show signed error at a single scan; cohort RMSE includes every valid scan.",
             fontsize=9.3, color=ink)
    fig.savefig(HERE / "profiles.png", dpi=175, facecolor="white")
    plt.close(fig)
    print(f"Material {mid}, source current indices {chosen.tolist()}, last frames {final.tolist()}")


if __name__ == "__main__":
    main()
