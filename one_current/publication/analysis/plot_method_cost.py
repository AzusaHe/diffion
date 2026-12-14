"""Plot one matched accuracy/cost comparison using the archived result tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator

PACKET = Path(__file__).resolve().parents[1]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    rows = read_rows(PACKET / "tables/synthetic_accuracy_cost_300.csv")
    ttt = read_rows(PACKET.parent / "clean_gaussian/ttt_290_results/accuracy_cost.csv")
    base, = [r for r in ttt if (r["domain"], r["currents"], r["architecture"], r["seed"]) ==
             ("gaussian_noisy", "1", "fno", "0") and r["n_test"] == "300"]
    records = [("Frozen FNO start", "#464f5c", float(base["baseline_inference_s_per_material"]),
                float(base["D_before_median_pct"]), float(base["t_before_median_rmse"]))]
    methods = [
        ("FNO + TTT", "FNO + TTT", "#816395"),
        ("Standard PINN", "Standard PINN", "#816395"),
        ("Data-first + correction · w = 1", "Correction PINN (w = 1)", "#816395"),
        ("Bayesian optimization", "Bayesian optimization", "#146c79"),
        ("Nelder–Mead", "Nelder–Mead", "#146c79"),
        ("CMA-ES", "CMA-ES", "#146c79"),
        ("Local JAX L-BFGS-B", "JAX L-BFGS-B", "#146c79"),
    ]
    for method, label, color in methods:
        row, = [r for r in rows if (r["test_domain"], r["currents"], r["grid_x_t"], r["method"]) ==
                ("gaussian_noisy", "1", "290x151", method) and r["start"] in ("", "FNO")
                and r["curve_anchor"] in ("", "off")]
        assert row["n_materials"] == "300"
        records.append((label, color, *[float(row[k]) for k in ("time_s_per_material", "D_relative_L2_pct", "t_plus_RMSE")]))
    fig, axes = plt.subplots(1, 3, figsize=(12.7, 6.1), sharey=True)
    panels = [
        ("Time per material (s)", [0.001, 0.1, 10, 100], ["0.001", "0.1", "10", "100"], (0.00025, 580)),
        ("D relative L₂ (%)", [0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"], (0.18, 110)),
        ("t₊ RMSE", [0.002, 0.01, 0.05, 0.2], [".002", ".01", ".05", ".2"], (0.0012, 0.4)),
    ]
    for j, (ax, (title, ticks, labels, limits)) in enumerate(zip(axes, panels)):
        ax.set_xscale("log")
        ax.set_xlim(limits)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=12)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FixedFormatter(labels))
        ax.minorticks_off()
        ax.grid(axis="x", color="#e0e3e6", lw=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#97a2a8")
        ax.tick_params(axis="both", length=0, pad=6, labelsize=10)
        for y, (_, color, *values) in enumerate(records):
            value = values[j]
            ax.axhline(y, color="#edf0f2", zorder=0, lw=0.8)
            ax.plot(value, y, marker="o", markersize=7.5, color=color)
            ax.annotate(f"{value:.3g}", (value, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=9)
    axes[0].set_yticks(range(len(records)), [r[0] for r in records])
    axes[0].set_ylim(len(records) - 0.55, -0.55)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.76, bottom=0.22, wspace=0.19)
    fig.text(0.034, 0.94, "What does refinement buy from the same FNO start?", fontsize=21, weight="bold")
    fig.text(0.035, 0.885, "Corrected Gaussian noise   ·   One current   ·   290 × 151   ·   300 matched test materials", fontsize=12)
    fig.text(0.035, 0.116, "Lower is better in all three panels. Errors are medians on each material’s observed range. Times are means on logarithmic axes.", fontsize=10)
    fig.text(0.035, 0.072, "GPU for frozen inference, TTT and PINN. CPU for numerical fits. Shared training and search are excluded. Frozen inference was batched.", fontsize=10)
    fig.savefig(PACKET / "figures/refinement_cost_accuracy.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
