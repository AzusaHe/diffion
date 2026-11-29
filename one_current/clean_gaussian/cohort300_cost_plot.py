"""Offline time–accuracy scatter plots for each benchmark cohort and method family."""
import io
import re
from html import escape
from math import ceil, floor, isfinite, log10

import matplotlib as mpl
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator


COLORS = {"Inverse models": "#176787", "Test-time training": "#a54a17",
          "PINN refinement": "#76528b", "Numerical methods": "#14745e"}
METRICS = (("d_error", "Diffusivity D(c)", "Relative L₂ error (%)"),
           ("t_error", "Transference number t₊(c)", "RMSE"))


def time_label(seconds):
    if seconds < 0.001:
        return f"{seconds * 1e6:.3g} µs"
    if seconds < 1:
        return f"{seconds * 1000:.3g} ms"
    return f"{seconds:.3g} s"


def log_ticks(low, high):
    """Keep narrow single-family ranges readable and broad time ranges uncluttered."""
    span = log10(high / low)
    if span < 0.62:
        return [v for v in MaxNLocator(nbins=4).tick_values(low, high) if low <= v <= high]
    multiples = (1, 2, 3, 5, 7) if span < 1.2 else (1, 2, 5) if span < 2 else (1, 3) if span < 3 else (1,)
    step = max(1, ceil(span / 5))
    return [v for exponent in range(floor(log10(low)), ceil(log10(high)) + 1)
            if exponent % step == 0
            for multiple in multiples if low <= (v := multiple * 10.0**exponent) <= high]


def set_axis(ax, direction, values, label):
    axis = ax.xaxis if direction == "x" else ax.yaxis
    set_scale = ax.set_xscale if direction == "x" else ax.set_yscale
    set_limits = ax.set_xlim if direction == "x" else ax.set_ylim
    set_label = ax.set_xlabel if direction == "x" else ax.set_ylabel
    lo, hi = min(values), max(values)
    if lo > 0:
        margin = 10 ** max(0.052, 0.055 * log10(hi / lo))
        limits = lo / margin, hi * margin
        set_scale("log")
        set_limits(*limits)
        axis.set_major_locator(FixedLocator(log_ticks(*limits)))
        axis.set_minor_locator(NullLocator())
        label += " · log scale"
    else:
        set_limits(0, hi * 1.08 if hi else 1)
        axis.set_major_locator(MaxNLocator(nbins=5))
    axis.set_major_formatter(FuncFormatter(lambda value, _: time_label(value) if direction == "x" else f"{value:.3g}"))
    set_label(label, color="#344c44", labelpad=7)


def scatter_svg(indexed, metric, subject, ylabel, prefix):
    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": prefix, "font.family": "DejaVu Sans",
                         "font.size": 12, "axes.unicode_minus": False}):
        figure = Figure(figsize=(5.4, 3.8), facecolor="white")
        ax = figure.subplots()
        figure.subplots_adjust(left=0.16, right=0.97, bottom=0.18, top=0.96)
        descriptions = {}
        for index, row in indexed:
            seconds, error = row["seconds"], row[metric]
            color = COLORS[row["family"]]
            count = row["currents"]
            ax.plot(seconds, error, linestyle="none", marker="o" if count == 1 else "s",
                    markersize=5.6, markeredgewidth=1.05, markeredgecolor=color,
                    markerfacecolor="white" if row["domain"] == "Clean" else color, gid=f"trade-point-{index}")
            descriptions[index] = (f'{row["method"]} · {row["domain"]} · {row["grid"]} · '
                                   f'{count} current{"s" if count == 3 else ""} · {row["condition"]}. '
                                   f'{time_label(seconds)} per material. {ylabel} {error:.4g}.')
        set_axis(ax, "x", [row["seconds"] for _, row in indexed], "Mean time per test material")
        set_axis(ax, "y", [row[metric] for _, row in indexed], ylabel)
        ax.set_axisbelow(True)
        ax.grid(True, color="#dae5de", linewidth=0.65)
        ax.tick_params(length=0, pad=4, colors="#385047", labelsize=11)
        ax.spines[["right", "top"]].set_visible(False)
        for spine in (ax.spines["left"], ax.spines["bottom"]):
            spine.set_color("#92a79a")
        stream = io.StringIO()
        FigureCanvasSVG(figure).print_svg(stream, metadata={"Date": None})
    svg = stream.getvalue()
    svg = svg[svg.index("<svg "):]
    svg = re.sub(r"<metadata>.*?</metadata>", "", svg, flags=re.S)
    # Matplotlib emits a global * rule. Scope the inherited properties to this inline SVG.
    svg = re.sub(r'<style type="text/css">.*?</style>', "", svg, flags=re.S)
    # Matplotlib writes reusable marker paths inside the first plotted point.
    # Keep their definitions visible when a filter hides that point.
    definitions = re.findall(r"<defs>(.*?)</defs>", svg, flags=re.S)
    svg = re.sub(r"<defs>.*?</defs>", "", svg, flags=re.S)
    root_end = svg.index(">") + 1
    svg = svg[:root_end] + "<defs>" + "".join(definitions) + "</defs>" + svg[root_end:]
    svg = svg.replace("<svg ", f'<svg role="group" aria-label="{escape(subject)} error versus mean time per material" '
                               'style="stroke-linejoin:round;stroke-linecap:butt" ', 1)
    svg = re.sub(r'id="([^"]+)"', lambda m: f'id="{prefix}-{m[1]}"', svg)
    svg = svg.replace('href="#', f'href="#{prefix}-').replace("url(#", f"url(#{prefix}-")

    def interactive_point(match):
        index = int(match[1])
        return (f'<g id="{prefix}-trade-point-{index}" class="trade-point" data-record="{index}">'
                f'<title>{escape(descriptions[index])}</title>')

    svg = re.sub(rf'<g id="{prefix}-trade-point-(\d+)">', interactive_point, svg)
    return "\n".join(line.rstrip() for line in svg.splitlines())


def scatter_views(records):
    for row in records:
        if (row["family"] not in COLORS or row["n"] not in (6, 300) or row["currents"] not in (1, 3)
                or row["domain"] not in ("Clean", "Corrected Gaussian")
                or not isfinite(row["seconds"]) or row["seconds"] <= 0
                or any(not isfinite(row[k]) or row[k] < 0 for k, _, _ in METRICS)):
            raise ValueError(f"Invalid timing or accuracy for {row['method']}")
    views = []
    for size in (300, 6):
        cohort = [(index, row) for index, row in enumerate(records) if row["n"] == size]
        if not cohort:
            continue
        families = [family for family in COLORS if any(row["family"] == family for _, row in cohort)]
        for family_index, family in enumerate([""] + (families if len(families) > 1 else [])):
            selected = [(index, row) for index, row in cohort if not family or row["family"] == family]
            hide = " hidden" if family or size != 300 else ""
            figures = []
            for metric, subject, ylabel in METRICS:
                prefix = f"cost-scatter-{size}-{family_index}-{metric}"
                svg = scatter_svg(selected, metric, subject, ylabel, prefix)
                figures.append(f"<figure><figcaption>{escape(subject)}</figcaption>{svg}</figure>")
            views.append(f'<div class="cost-scatter-pair" data-cohort="{size}" data-family="{escape(family)}"{hide}>'
                         + "".join(figures) + "</div>")
    return "".join(views)
