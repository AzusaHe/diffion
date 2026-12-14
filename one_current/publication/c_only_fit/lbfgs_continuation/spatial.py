"""Compute clean-field RMSE by position for the archived and continued field fits."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
PILOT = OUT.parent
sys.path.insert(0, str(PILOT))
from paired_first_current import INDEX, quadrature_predictions, trajectories


def read_scores(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def spatial_errors():
    prior = {(int(r["material_id"]), int(r["currents"])): r
             for r in read_scores(PILOT / "lbfgs_measurements.csv")}
    final = {}
    for row in read_scores(OUT / "measurements.csv"):
        key = (int(row["material_id"]), int(row["currents"]))
        if key not in final or int(row["additional_iterations"]) >= int(final[key]["additional_iterations"]):
            final[key] = row
    assert len(prior) == len(final) == 16
    with np.load(INDEX) as archive:
        group = np.flatnonzero(archive["split"] == "val")[:8]
        materials, choices = archive["ids"][group], archive["chosen"][group]
    bins = np.arange(290)
    wall = (bins < 29) | (bins >= 261)
    result = []
    for mid, ids in zip(materials, choices):
        clean, _, mask, tau, currents = trajectories(mid, ids)
        for k in (1, 3):
            key = (int(mid), k)
            stem = f"material_{mid:06d}_{k}current"
            paths = (PILOT / "cases" / (stem + "_lbfgs.pt"), OUT / "cases" / (stem + ".pt"))
            for stage, path, score in zip(("starting_weights", "final_weights"), paths, (prior[key], final[key])):
                weights = torch.load(path, map_location="cpu", weights_only=True)["weights"]
                movie = quadrature_predictions(weights, mask, tau, currents, k)
                cell_mse = np.mean((3000 * (movie - clean[:k][mask[:k]])) ** 2, axis=0)
                for label, region in (("clean_rmse_mM", slice(None)), ("clean_wall_rmse_mM", wall),
                                      ("clean_interior_rmse_mM", ~wall)):
                    np.testing.assert_allclose(np.sqrt(cell_mse[region].mean()), float(score[label]), atol=.002, rtol=0)
                rmse = np.sqrt(cell_mse)
                for b in bins:
                    result.append(dict(material_id=int(mid), currents=k, stage=stage, bin=int(b),
                                       x_over_L=(b+.5)/290, clean_rmse_mM=rmse[b]))
    return result


def plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.85), sharex=True, sharey=True)
    for ax, k, title in zip(axes, (1, 3), ("One current", "Three currents")):
        for stage, label, color, style in (("starting_weights", "Before continuation", "#747d87", "--"),
                                           ("final_weights", "After continuation", "#067568", "-")):
            subset = [r for r in rows if r["currents"] == k and r["stage"] == stage]
            profiles = np.array([r["clean_rmse_mM"] for r in subset]).reshape(8, 290)
            ax.plot((np.arange(290)+.5)/290, np.median(profiles, axis=0), label=label, color=color,
                    ls=style, lw=2.3)
        ax.set_yscale("log")
        ax.axvspan(0,.1, color="#efe4cf", alpha=.8, lw=0, zorder=0)
        ax.axvspan(.9,1,color="#efe4cf", alpha=.8, lw=0, zorder=0)
        ax.set(xlim=(0, 1), xlabel="Normalized position (x/L)")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=12)
        ax.grid(axis="y",which="major",linestyle="-",color="#d8dedc",lw=.7)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Clean-field RMSE (mM, log scale)")
    fig.subplots_adjust(left=.09,right=.98,bottom=.2,top=.72,wspace=.12)
    fig.text(.06,.92,"Where does concentration error remain?",fontsize=19,fontweight="bold",color="#213634")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper left",
               bbox_to_anchor=(.052,.89), frameon=False, fontsize=10)
    fig.text(.06,.06,"At each bin: RMSE over valid frames and currents, then median across eight materials. Shading marks the outer 10% at each wall.",fontsize=10)
    fig.savefig(OUT / "spatial_error.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with torch.no_grad():
        results = spatial_errors()
    with (OUT / "spatial_error.csv").open("w", newline="", encoding="utf-8") as handle:
        output = csv.DictWriter(handle, fieldnames=list(results[0]))
        output.writeheader()
        output.writerows(results)
    plot(results)
