"""Render wall-clock costs and schedules from the matched benchmark and binned pilot."""
from html import escape
from math import isfinite

if __package__:
    from .cohort300_cost_plot import scatter_views
else:
    from cohort300_cost_plot import scatter_views


def duration(value, spread=None):
    if value is None:
        return "—"
    if value == 0 and not spread:
        return "0 s"
    if value >= 3600:
        factor, unit = 1 / 3600, "h"
    elif value >= 60:
        factor, unit = 1 / 60, "min"
    elif value < 0.001:
        factor, unit = 1e6, "µs"
    elif value < 1:
        factor, unit = 1e3, "ms"
    else:
        factor, unit = 1, "s"
    displayed = f"{value * factor:,.3g}"
    if spread is not None:
        displayed += f" ± {spread * factor:,.2g}"
    return f"{displayed} {unit}"


def control(name, label, options):
    choices = "".join(f'<option value="{escape(str(value), quote=True)}">{escape(text)}</option>'
                      for value, text in options)
    return f'<label>{escape(label)}<select id="cost-{name}">{choices}</select></label>'


def error_value(value, spread, unit=""):
    text = f"{value:.4g}"
    if spread is not None:
        text += f" ± {spread:.2g}"
    return text + unit


def cost_view(records):
    families = list(dict.fromkeys(r["family"] for r in records))
    grids = list(dict.fromkeys(r["grid"] for r in records))
    filters = [
        control("cohort", "Evaluation cohort", [(300, "300 matched materials"), (6, "6-material PINN pilot")]),
        control("family", "Method family", [("", "All methods"), *((v, v) for v in families)]),
        control("grid", "Observation grid", [("", "All grids"), *((v, v) for v in grids)]),
        control("domain", "Test observations", [("", "Both domains"), ("Clean", "Clean"), ("Corrected Gaussian", "Corrected Gaussian")]),
        control("currents", "Currents per material", [("", "1 and 3"), (1, "1 current"), (3, "3 currents")]),
    ]
    columns = ("Method", "Per test material", "D error", "t₊ RMSE", "t₊ relative L₂", "Test observations", "Configuration", "Budget and stopping rule",
               "Shared training", "Validation search", "Objective calls",
               "Device", "What the timer includes")
    headers = "".join(f'<th scope="col">{escape(c)}</th>' for c in columns)
    rows = []
    for index, r in enumerate(records):
        if r["n"] not in (6, 300) or r["currents"] not in (1, 3) or r["domain"] not in ("Clean", "Corrected Gaussian"):
            raise ValueError(f"Invalid cost cohort for {r['method']}")
        for key in ("seconds", "sd", "shared_s", "shared_sd", "setup_s", "setup_sd", "d_error_sd", "t_error_sd", "t_relative_sd"):
            value = r.get(key)
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError(f"Invalid {key} for {r['method']}")
        if r["seconds"] is None or r["seconds"] <= 0:
            raise ValueError(f"Expected a measured positive test time for {r['method']}")
        for key in ("d_error", "t_error", "t_relative"):
            if not isfinite(r[key]) or r[key] < 0:
                raise ValueError(f"Invalid paired {key} for {r['method']}")
        attrs = dict(record=index, cohort=r["n"], family=r["family"], method=r["method"], grid=r["grid"], domain=r["domain"],
                     currents=r["currents"], seconds=r["seconds"], shared=r.get("shared_s"))
        attributes = " ".join(f'data-{k}="{escape(str(v), quote=True)}"' for k, v in attrs.items() if v is not None)
        hide = " hidden" if r["n"] != 300 else ""
        count = f"{r['currents']} current" + ("s" if r["currents"] == 3 else "")
        condition = f'{escape(r["domain"])}<small>{escape(r["grid"])} · {count}</small>'
        cells = [r["condition"], r["budget"],
                 duration(r.get("shared_s"), r.get("shared_sd")), duration(r.get("setup_s"), r.get("setup_sd")),
                 r.get("calls") or "—", r["device"], r["timed"]]
        rows.append(f'<tr {attributes}{hide}><th scope="row">{escape(r["method"])}<small>{escape(r["family"])}</small></th>'
                    f'<td>{duration(r["seconds"], r.get("sd"))}</td>'
                    f'<td>{error_value(r["d_error"], r.get("d_error_sd"), "%")}</td>'
                    f'<td>{error_value(r["t_error"], r.get("t_error_sd"))}</td>'
                    f'<td>{error_value(r["t_relative"], r.get("t_relative_sd"), "%")}</td><td>{condition}</td>'
                    + "".join(f"<td>{escape(str(c))}</td>" for c in cells) + "</tr>")
    metric = control("metric", "Compare", [("seconds", "Time per test material"), ("shared", "Shared training time")])
    return f"""<section class="view" id="cost" aria-labelledby="cost-title">
      <h2 id="cost-title">Computation cost</h2>
      <p class="intro">Compare measured wall-clock time for the same test domain and current count.
      Per-material time covers the inference, adaptation or refinement stages listed for each method.
      Shared training is the cost of fitting one checkpoint. Workflows that reuse a checkpoint share that cost.
      The three 20 × 13 TTT repeats also share one validation search.</p>
      <div class="chart-controls cost-filters">{''.join(filters)}</div>
      <section class="figure-box cost-trade" aria-labelledby="trade-heading"><h3 id="trade-heading">Time versus accuracy</h3>
      <p>Each point pairs mean time per test material with the median property error over the materials’ observed concentration ranges.
      For three independently trained models, the point uses the mean of the three timings and the three cohort medians.
      Points toward the lower left give lower error in less time. Select a point to see its t₊ relative L₂ error alongside RMSE.</p>
      <div class="trade-legend" aria-label="Method families">
      <span><i style="--family-color:#176787"></i>Inverse models</span><span><i style="--family-color:#a54a17"></i>Test-time training</span>
      <span><i style="--family-color:#76528b"></i>PINN refinement</span><span><i style="--family-color:#14745e"></i>Numerical methods</span></div>
      <p class="plot-note">Circles show one current and squares show three. Hollow markers show clean data and filled markers show corrected Gaussian data.
      Both panels use the same time axis. Axes stay fixed within each cohort and method family.</p>
      {scatter_views(records)}
      <p id="trade-empty" hidden>No measured configurations match these filters.</p>
      <div class="trade-inspector" id="trade-inspector">
      <label for="trade-choice">Inspect a configuration</label><select id="trade-choice" aria-describedby="trade-detail"></select>
      <div id="trade-detail">Select a point or choose a configuration to see its timing, errors and test conditions.</div></div></section>
      <details class="cost-ranges"><summary>Time ranges and shared training costs</summary>
      <section class="figure-box"><h3>Time by method and observation grid</h3>
      <div class="chart-controls">{metric}</div>
      <p class="plot-note">Each line spans the lowest to highest recorded mean among the selected configurations.
      A dot indicates a single value. Distances on the time axis are logarithmic.</p>
      <div class="cost-chart" id="cost-chart" aria-label="Measured time ranges by method"></div></section></details>
      <h3>Test conditions and timing</h3>
      <p>The 290 × 151 PINNs have a fixed budget of <strong>500 optimizer updates per material</strong>.
      Standard training uses all 500 jointly. Data-first + correction uses 236 for field prefit, 139 for joint fitting,
      and 125 for correction. FNO + TTT starts add upstream adaptation. The 20 × 13 pilot counts TTT inside its 1,000-update budget.</p>
      <p class="note">± gives the sample standard deviation across three independent trainings where available.
      A dash marks an unavailable or inapplicable measurement. The timer column gives the actual batch size or timing population where recorded.
      Some 290 × 151 PINN fits shared the RTX 4090 with other jobs. CUDA graph capture and reuse also affected their wall times.</p>
      <p id="cost-count" role="status"></p>
      <div class="table-scroll cost-table" role="region" aria-label="Measured costs and test conditions" tabindex="0">
      <table><caption class="sr-only">Costs and budgets by benchmark condition</caption><thead><tr>{headers}</tr></thead>
      <tbody>{''.join(rows)}</tbody></table></div>
      <details><summary>Coverage of the 300-material comparison</summary>
      <p>The native 290 × 151 clean CNN-MLP + TTT study has no published timing. The corrected-noise 20 × 13 TTT
      and native CNN studies lack full-cohort retests. The clean 20 × 13 Bayesian optimization pilot covered 30
      materials, and the imported clean JAX study covered 255. The default comparison requires a completed
      accuracy evaluation on the matched 300 materials.</p></details></section>"""
