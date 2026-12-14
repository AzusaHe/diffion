"""Offline figures and reference-point scoring for the operando experiment."""
import base64
import io
from html import escape

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.figure import Figure


COLORS = {"FNO": "#26748b", "CNN-MLP": "#6093c1", "Standard PINN": "#9a5281",
          "Nelder–Mead": "#237860", "CMA-ES": "#8c7827", "Bayesian optimization": "#b75e25",
          "JAX L-BFGS-B": "#543c86"}
CELL_COLORS = {"A": "#196e70", "B": "#a75721", "G": "#675394"}


def property_curves(theta, concentration_m):
    u = np.clip(np.asarray(concentration_m, dtype=float) / 6, 0, 1)
    basis = np.stack(((1-u)**3, 3*u*(1-u)**2, 3*u**2*(1-u), u**3), axis=-1)
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (8,) or not np.isfinite(theta).all():
        raise ValueError("Expected eight finite transport coefficients")
    return 1e-12 * 20.0**(basis @ theta[:4]), -0.25 + 1.25 * (basis @ theta[4:])


def reference_scores(theta, reference, bounds):
    scores = {}
    for name, index in (("D", 0), ("t", 1)):
        points = [r for r in reference[name] if bounds[0] <= r[0] <= bounds[1]]
        scores[name + "_n"] = len(points)
        scores[name + "_relative"] = scores[name + "_rmse"] = None
        if points:
            concentrations, values, _ = np.asarray(points).T
            delta = property_curves(theta, concentrations)[index] - values
            scores[name + "_rmse"] = float(np.sqrt(np.mean(delta**2)))
            if np.linalg.norm(values):
                scores[name + "_relative"] = float(100 * np.linalg.norm(delta) / np.linalg.norm(values))
    return scores


def image(figure, description):
    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "operando290"}):
        output = io.BytesIO()
        FigureCanvasSVG(figure).print_svg(output, metadata={"Date": None})
    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return f'<img alt="{escape(description, quote=True)}" src="data:image/svg+xml;base64,{encoded}">'


def chart():
    fig = Figure(figsize=(5.35, 3.05), layout="constrained")
    ax = fig.subplots()
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#dfe9e3", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
    return fig, ax


def property_plot(rows, reference, bounds, key):
    fig, ax = chart()
    index = 0 if key == "D" else 1
    factor = 1e12 if key == "D" else 1
    x = np.linspace(*bounds, 301)
    for row in rows:
        y = property_curves(row["theta"], x)[index] * factor
        ax.plot(x, y, color=COLORS[row["method"]], linewidth=1.6,
                linestyle="--" if row["start"] == "center" else "-")
    ref = [r for r in reference[key] if bounds[0] <= r[0] <= bounds[1]]
    if ref:
        xref, y, uncertainty = np.asarray(ref).T
        ax.errorbar(xref, y*factor, yerr=uncertainty*factor, capsize=3, color="#23362d",
                    fmt="o", markersize=4, zorder=10, elinewidth=1.1)
    name = "Diffusivity" if key == "D" else "Transference number"
    ax.set_ylabel("D (10⁻¹² m²/s)" if key == "D" else "t₊ relative to solvent")
    ax.set_xlabel("Measured salt concentration (mol/L)")
    ax.set_xlim(*bounds)
    return image(fig, name + " estimates and independent reference measurements over the observed range")


def comparison_property_plot(case_rows, reference, key):
    """Draw each run only on its observed support, with axes fixed across methods."""
    kind, index, scale, axis_label, model_limits = {
        "D": ("Diffusivity", 0, 1e12, "D (10⁻¹² m²/s)", (1, 20)),
        "t": ("Transference number", 1, 1, "t₊ relative to solvent", (-0.25, 1)),
    }[key]
    fig, ax = chart()
    bounds = []
    for case, row in case_rows:
        cell, step = case["cell"], case["step"]
        low, high = case["observed_c_M"]
        bounds.append((low, high))
        x = np.linspace(low, high, 301)
        y = property_curves(row["theta"], x)[index] * scale
        ax.plot(x, y, color=CELL_COLORS[cell], linestyle="-" if int(step) == 3 else "--",
                linewidth=2, label=f"Cell {cell} · step {step}")

    points = [p for p in reference[key] if any(low <= p[0] <= high for low, high in bounds)]
    ymin, ymax = model_limits
    if points:
        xref, values, errors = np.asarray(points).T
        values, errors = values * scale, errors * scale
        ax.errorbar(xref, values, yerr=errors, fmt="o", color="#23362d", capsize=3,
                    markersize=3.5, elinewidth=1, zorder=5)
        ymin = min(ymin, np.min(values - errors))
        ymax = max(ymax, np.max(values + errors))
    padding = (ymax - ymin) * 0.04
    ax.set_ylim(ymin - padding, ymax + padding)
    ax.set_xlim(min(low for low, _ in bounds), max(high for _, high in bounds))
    ax.set_xlabel("Measured salt concentration (mol/L)")
    ax.set_ylabel(axis_label)
    selection = case_rows[0][1]
    start = "" if selection["start"] == "direct" else f", {selection['start']} start"
    return image(fig, f"{kind} for {selection['method']}{start} across Cells A, B and G, "
                      "with separate curves for each step and independent reference measurements")


def field_plot(method, times_s, x, measured, predicted):
    fig, ax = chart()
    times_s, x = np.asarray(times_s), np.asarray(x)
    measured = np.asarray(measured)
    if measured.shape != (len(times_s), len(x)) or not len(times_s):
        raise ValueError("Native measurement coordinates and profiles disagree")
    good = predicted is not None and np.asarray(predicted).shape == measured.shape
    colors = ("#286e68", "#996529", "#654d83")
    selected = np.unique([0, (len(times_s)-1)//2, len(times_s)-1])
    for idx, color in zip(selected, colors):
        ax.scatter(x, measured[idx], color=color, s=4, alpha=0.52, linewidths=0)
        line = predicted[idx] if good else np.full(x.shape, np.nan)
        ax.plot(x, line, color=color, linewidth=1.5, label=f"{times_s[idx]/60:.1f} min")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Model-oriented position (x/L)")
    ax.set_ylabel("Salt concentration (mol/L)")
    ax.legend(loc="best", fontsize=8, ncol=len(selected), framealpha=0.9)
    return image(fig, f"Measured concentrations at three acquisition times, with common forward simulation for {method}")


def cost_plot(rows):
    fig, ax = chart()
    for row in rows:
        if row["rmse_m"] is not None and row["seconds"] > 0:
            ax.scatter(row["seconds"], row["rmse_m"], s=52, marker="s" if row["start"] == "center" else "o",
                       color=COLORS[row["method"]], edgecolors="white", linewidths=0.6, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Estimation time per experimental run (s, log scale)")
    ax.set_ylabel("Concentration RMSE (mol/L)")
    return image(fig, "Estimation time versus concentration RMSE on measured positions and positive-time frames")
