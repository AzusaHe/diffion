"""Build the self-contained, cohort-level companion to the full benchmark."""
import argparse
import base64
import io
import json
from html import escape
from pathlib import Path
from itertools import groupby

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator

if __package__:
    from . import cohort300_cost, cohort300_models, cohort300_pinn_cost, cohort300_pinn_plots, cohort300_refinement
    from .cohort300_pinn_training import pilot_training
else:
    import cohort300_cost
    import cohort300_models
    import cohort300_pinn_cost
    import cohort300_refinement
    import cohort300_pinn_plots
    from cohort300_pinn_training import pilot_training


HERE = Path(__file__).resolve().parent
FULL_REPORT = HERE / "Clean_Gaussian_Benchmark.html"
OUTPUT = HERE / "Clean_Gaussian_Benchmark_300.html"


def table(columns, rows, caption):
    """Emit aggregate text cells only. The data stores never enter the document."""
    heads = "".join(f'<th scope="col">{escape(str(name))}</th>' for name in columns)
    body = []
    for row in rows:
        if len(row) != len(columns):
            raise ValueError(f"Unexpected number of columns in {caption}")
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in row)
        body.append(f"<tr>{cells}</tr>")
    return (f'<div class="table-scroll" role="region" aria-label="{escape(caption)}" tabindex="0">'
            f'<table><caption class="sr-only">{escape(caption)}</caption><thead><tr>{heads}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def result_panel(section):
    title, columns, rows = section["title"], section["columns"], section["rows"]
    filters = ""
    if "Observations" in columns and len(rows) > 10 and section["id"] not in {"pinn290", "pinn20"}:
        i = columns.index("Observations")
        values = list(dict.fromkeys(r[i] for r in rows))
        if len(values) > 1:
            choices = "".join(f"<option>{escape(v)}</option>" for v in values)
            filters = (f'<label class="filter">Table observations <select data-column="{i}">'
                       f'<option value="">All observations</option>{choices}</select></label>')
    notes = "".join(f'<p class="note">{escape(note)}</p>' for note in section.get("notes", []))
    for label, url in section.get("links", []):
        notes += f'<p class="note"><a href="{escape(url, quote=True)}">{escape(label)}</a></p>'
    figures = section.get("figure_html", "")
    guide = ('<p><a href="#pinn-training">PINN training methods and stage budgets</a></p>'
             if section["id"] in {"pinn290", "pinn20"} else "")
    return (f'<section class="view" id="{escape(section["id"])}" aria-labelledby="{escape(section["id"])}-title">'
            f'<h2 id="{escape(section["id"])}-title">{escape(title)}</h2>'
            f'<p class="intro">{escape(section["intro"])}</p>{guide}{figures}{filters}{table(columns, rows, title)}{notes}</section>')


def domain_values(entry):
    """Ordinary plots have one current-to-scores map, PINN plots have one per domain."""
    return entry["domains"] if "domains" in entry else {None: entry["values"]}


def start_values(score):
    if "initial" in score:
        return [score["initial"]]
    return score.get("starts", [])


def interval_plot(series, metric, label, comparison, axis_max=None, numerical=False):
    """Plot unrounded cohort statistics, with each study group on its own rows."""
    pos = 0
    tick_positions, tick_labels, headings = [], [], []
    styles = {1: (-0.16, "#096b5a", "o"), 3: (0.16, "#ac512c", "s")}
    groups = [(group, list(items)) for group, items in groupby(series, key=lambda row: row["group"])]
    dual_domains = any(len(domain_values(entry)) > 1 for entry in series)
    row_height = 0.46 if dual_domains else 0.33
    # Multiple starts share one winning fit. Give each start its own labeled row.
    extra_rows = sum(len({s["label"] for values in domain_values(entry).values()
                          for score in values.values() for s in score.get("starts", [])}) for entry in series)
    height = max(1.85, row_height * (len(series) + extra_rows) + 0.29 * len(groups) + 0.46)
    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "diffion-cohort300",
                         "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
                         "font.size": 11.5, "axes.unicode_minus": False}):
        fig = Figure(figsize=(4.55, height), facecolor="white")
        ax = fig.subplots()
        minimum, maximum = float("inf"), 0.
        for group, entries in groups:
            if pos:
                ax.axhline(pos - 0.48, color="#e1e9e4", linewidth=0.7)
            headings.append(len(tick_labels))
            tick_positions.append(pos)
            tick_labels.append(group)
            pos += 0.84
            for entry in entries:
                tick_positions.append(pos)
                tick_labels.append(entry["label"].removeprefix(group + " · "))
                domains = domain_values(entry)
                start_rows = {}
                for domain, values in domains.items():
                    for count, (offset, color, marker) in styles.items():
                        if count not in values:
                            continue
                        score = values[count]
                        value, deviation = score[metric]
                        minimum = min(minimum, value - (deviation or 0))
                        maximum = max(maximum, value + (deviation or 0))
                        y = pos + (offset if len(values) > 1 else 0)
                        if len(domains) > 1:
                            y = pos + 1.4 * offset + (-0.10 if domain == "Clean" else 0.10)
                        for start in start_values(score):
                            initial = start[metric]
                            minimum, maximum = min(minimum, initial), max(maximum, initial)
                            if "starts" in score:
                                name = start["label"]
                                start_row = start_rows.setdefault(name, len(start_rows) + 1)
                                start_y = y + start_row
                            else:
                                start_y = y
                                ax.plot([initial, value], [y, y], color=color, alpha=.58, linewidth=1.35,
                                        solid_capstyle="butt", zorder=2)
                            ax.plot(initial, start_y, marker="|", color=color, markersize=8.5,
                                    markeredgewidth=1.4, linestyle="none", zorder=4)
                        ax.errorbar(value, y, xerr=deviation, fmt=marker, markersize=5.3,
                                    markerfacecolor="white" if domain == "Clean" else color,
                                    markeredgewidth=1.2, capsize=3.5, color=color, linewidth=1.45, zorder=3)
                for name, start_row in start_rows.items():
                    tick_positions.append(pos + start_row)
                    tick_labels.append(name + " start")
                pos += 1 + len(start_rows)
        ax.set_yticks(tick_positions, tick_labels)
        ax.set_ylim(pos - 0.45, -0.48)
        if numerical and minimum > 0 and maximum / minimum >= 20:
            ax.set_xscale("log")
            ax.set_xlim(minimum / 1.25, maximum * 1.25)
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 3)))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            label += " · log scale"
        else:
            ax.set_xlim(0, (axis_max or maximum) * 1.08)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="both", length=0, pad=5, colors="#344c44")
        for i in headings:
            ax.get_yticklabels()[i].set(fontweight="bold", color="#18352d")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce5df", linewidth=0.8)
        ax.spines[:].set_visible(False)
        renderer = FigureCanvasAgg(fig).get_renderer()
        widest = max(tick.get_window_extent(renderer).width for tick in ax.get_yticklabels())
        margin = max(0.345, (widest + 0.12 * fig.dpi) / fig.bbox.width)
        fig.subplots_adjust(left=margin, right=0.96, top=0.98, bottom=0.27 / height)
        svg = io.BytesIO()
        FigureCanvasSVG(fig).print_svg(svg, metadata={"Date": None})
    encoded = base64.b64encode(svg.getvalue()).decode("ascii")
    counts = sorted({count for row in series for values in domain_values(row).values() for count in values})
    currents = " and ".join(map(str, counts)) + (" current" if counts == [1] else " currents")
    domains = ", ".join(dict.fromkeys(domain for row in series for domain in domain_values(row) if domain))
    description = f"{comparison}. {label} for {currents}{' on ' + domains if domains else ''}. Exact scores are available in the results table."
    return (f'<figure><figcaption>{escape(label)}</figcaption><img alt="{escape(description, quote=True)}" '
            f'src="data:image/svg+xml;base64,{encoded}"></figure>')


def comparison_card(section, heading, finding, note, link_label):
    plots = "".join(interval_plot(section["plot_series"], metric, label, heading) for metric, label in
                    (("d", "Diffusivity · relative L₂ error (%)"), ("t", "Transference number · RMSE")))
    return (f'<section class="figure-box"><h3>{escape(heading)}</h3><p>{escape(finding)}</p>'
            '<div class="legend"><span><i class="dot"></i>1 current</span>'
            '<span><i class="square"></i>3 currents</span></div>'
            f'<div class="plots">{plots}</div><p class="plot-note">{escape(note)}</p>'
            f'<a href="#{escape(section["id"])}">{escape(link_label)} →</a></section>')


def selected_error_table(series):
    rows = []
    for entry in series:
        variant = entry["label"].removeprefix(entry["group"] + " · ")
        for domain, values in domain_values(entry).items():
            for count, score in sorted(values.items()):
                start = score["initial"]
                d0, t0 = cohort300_refinement.curve_scores(start["d"], start["t"])
                d1, t1 = cohort300_refinement.curve_scores(score["d"][0], score["t"][0])
                rows.append([entry["group"], variant, domain, count, d0, d1, t0, f"{start['t_relative']:.4g}",
                             t1, f"{score['t_relative'][0]:.4g}"])
    headings = ["Workflow", "Variant", "Observations", "Currents", "D start (%)", "D refined (%)",
                "t₊ start RMSE", "t₊ start relative L₂ (%)", "t₊ refined RMSE", "t₊ refined relative L₂ (%)"]
    return ('<details class="figure-values"><summary>Starting and refined errors for this figure</summary>'
            + table(headings, rows, "Selected PINN starting and refined errors") + '</details>')


def refinement_figures(title, cards, *, shared_scale, numerical=False):
    """Make each available slice selectable while keeping all plots available offline."""
    selections = [card.get("filters") or {"Comparison": card["heading"]} for card in cards]
    keys = list(selections[0])
    combos = [list(selected.values()) for selected in selections]
    if any(list(selected) != keys for selected in selections) or len({tuple(c) for c in combos}) != len(cards):
        raise ValueError(f"Ambiguous figure controls in {title}")
    controls = []
    if len(cards) > 1:
        for i, key in enumerate(keys):
            options = list(dict.fromkeys(c[i] for c in combos if c[:i] == combos[0][:i]))
            choices = "".join(f"<option>{escape(v)}</option>" for v in options)
            controls.append(f'<label>{escape(key)} <select data-chart-choice="{i}">{choices}</select></label>')
    plots = []
    metrics = (("d", "Diffusivity · relative L₂ error (%)"), ("t", "Transference number · RMSE"))
    limits = {m: max(max([score[m][0], *(s[m] for s in start_values(score))])
                     for c in cards for panel in c.get("panels", [c]) for row in panel["series"]
                     for values in domain_values(row).values() for score in values.values())
              for m, _ in metrics} if shared_scale else {}
    for i, card in enumerate(cards):
        panels = card.get("panels", [card])
        present = {(domain, count) for panel in panels for row in panel["series"]
                   for domain, values in domain_values(row).items() for count in values}
        legend = []
        for count, symbol, text in ((1, "dot", "1 current"), (3, "square", "3 currents")):
            for domain in (None, "Clean", "Corrected Gaussian"):
                if (domain, count) in present:
                    style = symbol + (" hollow" if domain == "Clean" else "")
                    legend.append(f'<span><i class="{style}"></i>{escape(domain + " · " if domain else "")}{text}</span>')
        figures = []
        for panel in panels:
            if len(panels) > 1:
                figures.append(f'<h4 class="chart-subheading">{escape(panel["heading"])}</h4>')
            paired_plots = "".join(interval_plot(panel["series"], metric, label, panel["heading"],
                                                 limits.get(metric), numerical) for metric, label in metrics)
            figures.append(f'<div class="plots">{paired_plots}</div>')
            if not numerical:
                figures.append(selected_error_table(panel["series"]))
        aliases = escape(" ".join(card.get("legacy_ids", [])), quote=True)
        stage_key = ('<p class="stage-key"><b aria-hidden="true">│</b> Starting error'
                     ' <span aria-hidden="true">·</span> Circle or square = refined error. '
                     'A line joins the two medians for each single-start fit. Lower error is farther left.</p>')
        plots.append(f'<div class="chart-slice" data-chart-index="{i}" data-aliases="{aliases}"{"" if i == 0 else " hidden"}>'
                     f'<div class="legend">{"".join(legend)}</div>{stage_key}{"".join(figures)}'
                     f'<p class="plot-note">{escape(card["note"])}</p></div>')
    selector_data = escape(json.dumps(combos, ensure_ascii=False), quote=True)
    return (f'<section class="figure-box chart-gallery" data-combinations="{selector_data}">'
            f'<h3>{escape(title)}</h3><div class="chart-controls">{"".join(controls)}</div>'
            f'{"".join(plots)}</section>')


def pilot_section(cards):
    """The actual coarse-observation PINNs have a smaller common pilot cohort."""
    rows = []
    for card in cards:
        for entry in card["series"]:
            name = entry["label"].removeprefix(entry["group"] + " · ")
            scores = []
            for count in (1, 3):
                value = entry["values"][count]
                scores.extend(cohort300_refinement.curve_scores(value["d"][0], value["t"][0]))
                scores.append(f"{value['t_relative'][0]:.4g}")
            rows.append([*card["filters"].values(), entry["group"], name, *scores])
    return dict(id="pinn20", title="PINN · 20 × 13 pilot",
                intro="These PINNs fit 20 × 13 observations. Accuracy is the median over the same six eligible pilot materials in every clean and corrected Gaussian comparison. Each fit has 1,000 total optimizer updates.",
                columns=[*cards[0]["filters"], "Workflow", "Variant",
                         "1 current · D (%)", "1 current · t₊ RMSE", "1 current · t₊ relative L₂ (%)",
                         "3 currents · D (%)", "3 currents · t₊ RMSE", "3 currents · t₊ relative L₂ (%)"],
                rows=rows, cards=cards, notes=["The 300-material study used 290 × 151 observations. The two cohorts support comparisons within each figure."],
                links=[("Open the full benchmark for the original pilot cohorts and schedules", "Clean_Gaussian_Benchmark.html#accuracy")])


def overview(model_sections, refinement_sections):
    studies = {section["id"]: section for section in model_sections}
    transfer = studies["transfer"]
    derivatives = studies["derivative-inputs"]
    adaptation = studies["adaptation"]
    repeated = "Points are means of three cohort medians. Whiskers show ±1 sample standard deviation across the three trainings."
    domain_card = comparison_card(transfer, "Training and testing on clean and noisy observations",
        "Read each row as training → testing. The FNO had lower average errors in both properties than the CNN-MLP in all eight comparisons across domain pairs and current counts.",
        repeated, "View all training and testing results")
    derivative_card = comparison_card(derivatives, "Standard inputs versus derivative inputs",
        "Adding cₜ, cₓ, cₓₓ and vₓ lowered D error in all eight comparisons. It also lowered t₊ error in all four FNO comparisons and in the one-current noisy CNN-MLP comparison.",
        repeated, "View derivative-input accuracy and cost")
    adaptation_card = comparison_card(adaptation, "Before and after test-time training",
        "After 150 adaptation updates, the median conservation residual decreased in all six available comparisons, while median D and t₊ errors increased.",
        "Each point is the median for 300 materials from one paired training run. Clean CNN-MLP adaptation has no published result at 290 × 151.",
        "View paired errors, residuals and adaptation times")
    panels = []
    for section in refinement_sections:
        gallery = section["figure_html"]
        link = f'<a class="figure-link" href="#{escape(section["id"])}">Open {escape(section["title"])} results table →</a>'
        if section["id"] == "pinn20":
            panels.append('<details class="pilot-figures"><summary>20 × 13 PINN pilot · six matched materials</summary>'
                          + gallery + link + '</details>')
        else:
            panels.append(gallery + link)
    return f"""<section class="view" id="overview" aria-labelledby="overview-title">
      <h2 id="overview-title">Results at a glance</h2>
      <p class="intro">The main comparisons use the same 300 held-out materials. The 20 × 13 PINN pilot has its own six-material figure.
      Noise means the corrected Gaussian observations. Lower values indicate better recovery of
      diffusivity <i>D</i>(<i>c</i>) and transference number <i>t</i><sub>+</sub>(<i>c</i>).
      Transference-number plots show RMSE. The accompanying tables also report relative L₂ error as a percentage.</p>
      {domain_card}{derivative_card}{adaptation_card}
      <h2 class="refinement-heading">Refinement comparisons</h2>
      <p>Select a PINN start and curve anchor to compare clean and corrected Gaussian results on the same axes. Hollow markers show clean inputs and filled markers show corrected noise. In both PINN and numerical comparisons, the vertical mark shows the error before refinement on the same materials and observed concentration ranges. <a href="#pinn-training">Compare PINN training methods</a>.</p>
      {"".join(panels)}
      <h3>Reading the comparisons</h3><div class="reading"><section><h4>What the spread measures</h4>
      <p>For each independently trained model, first take the median error over the 300 test materials.
      Then calculate the mean and sample standard deviation across the three runs (divisor 2).
      TTT compares the same checkpoint before and after adaptation.</p></section>
      <section><h4>Where the curves are scored</h4><p>Each material’s true and predicted curves are evaluated at
      301 concentrations on its observed interval, clipped to [0, 2]. Three currents can span a wider interval
      than one current. All repeats of a condition use the same intervals.</p></section></div></section>"""


def methods(db):
    models = {m["slug"]: m for m in db["architectures"]}
    details = []
    for key, label in (("fno_grid290", "FNO"), ("conv_mlp_grid290", "CNN-MLP"),
                       ("mlp", "Earlier dense MLP"), ("cnn", "Earlier native CNN")):
        model = models[key]
        notes = []
        for protocol, name in (("one", "One current"), ("three", "Three currents")):
            spec = model[protocol]
            layers = "".join(f"<li>{escape(line)}</li>" for line in spec["layers"])
            notes.append(f'<h4>{name} · {escape(str(spec["params"]))} parameters</h4><ul>{layers}</ul>')
        details.append(f'<details><summary>{label}</summary>{"".join(notes)}'
                       f'<p>{escape(model["activation"])}</p><p>{escape(model["optimizer"])}</p></details>')
    return '''<section class="view" id="methods" aria-labelledby="methods-title"><h2 id="methods-title">Methods and scoring</h2>
      <h3>Observations and training</h3><p>The matched evaluation cohort is the first 300 of the 389 held-out
      materials in the common split. The supervised FNO and MLP studies used 1,402 training and 156 validation
      materials. Each domain and current count had its own training run. For the 290 × 151 transfer study, a
      frozen checkpoint and its training-domain normalization were applied to both test domains.</p>
      <p>Corrected Gaussian observations come from the supplied noisy measurements for the stated input
      grid. Velocity targets, where used, are reconstructed from that current’s concentration series and
      recorded times. Costs are labeled as training time, inference time or per-material refinement time
      in the corresponding tables.</p>
      <h3>Transference-number error</h3>
      <p>For each material, evaluate the estimated and true <i>t</i><sub>+</sub> curves at 301 equally spaced concentrations
      spanning the selected observations, clipped to [0, 2]. RMSE is the root mean square of the curve differences.
      Relative L₂ error is 100 × RMSE / RMS(true <i>t</i><sub>+</sub>) on those same points. The comparison uses the
      median of the individual percentages. For three independent trainings it reports the mean and sample standard
      deviation of the three cohort medians. A small true curve norm makes the relative error more sensitive to a given absolute error.</p>
      <h3>PINN training methods</h3>
      <p>The 300-material PINNs use 500 Adam updates per material. The 20 × 13 pilot uses 1,000 total updates,
      including test-time training when applicable. <a href="#pinn-training">View the workflows, loss weights and stage budgets</a>.</p>
      <h3>Network architecture</h3>''' + "".join(details) + "</section>"


def build(source, output):
    text = source.read_text(encoding="utf-8")
    db = json.loads(text.split('<script id="benchmark" type="application/json">', 1)[1].split("</script>", 1)[0])
    matched = [row["id"] for row in db["materials"][:300]]
    if len(set(matched)) != 300 or matched != db["fine_df"]["ids"]:
        raise ValueError("The report does not contain the matched 300-material cohort")
    model_sections = cohort300_models.sections(db)
    expected = {m["id"]: m["chosen"] for m in db["materials"][:300]}
    archived = list(cohort300_refinement.archived_pinns(expected))
    pinn = cohort300_pinn_plots.pinn_cards(db, expected, archived)
    refinement_sections = cohort300_refinement.sections(db, archived, pinn["relative_by_archive"])
    fine_pinn = next(s for s in refinement_sections if s["id"] == "pinn290")
    fine_pinn.update(title="PINN · 290 × 151", cards=pinn["pinn290"])
    pilot = pilot_section(pinn["pinn20_table"])
    pilot["cards"] = pinn["pinn20"]
    refinement_sections.insert(refinement_sections.index(fine_pinn) + 1, pilot)
    titles = {"pinn290": "PINN refinement · 290 × 151 observations · 300 materials",
              "pinn20": "PINN refinement · 20 × 13 observations · six pilot materials",
              "numerical-methods": "Numerical methods"}
    for section in refinement_sections:
        section["figure_html"] = refinement_figures(titles[section["id"]], section["cards"],
                                                     shared_scale=section["id"] in {"pinn290", "pinn20"},
                                                     numerical=section["id"] == "numerical-methods")
    sections = model_sections + refinement_sections
    numerical = next(section for section in refinement_sections if section["id"] == "numerical-methods")
    costs = [row for section in model_sections for row in section["cost_rows"]]
    costs.extend(cohort300_pinn_cost.pinn_cost_rows(db, expected, archived, pinn["relative_by_archive"]))
    costs.extend(numerical["cost_rows"])
    ids = [section["id"] for section in sections]
    if "transfer" not in ids or len(set(ids + ["overview", "cost", "methods", "pinn-training"])) != len(ids)+4:
        raise ValueError("Invalid result navigation")
    nav = []
    groups = (("Report", [("overview", "Overview"), ("cost", "Computation cost")]),
              ("Inverse models", [(s["id"], s["title"]) for s in model_sections]),
              ("Refinement", [("pinn-training", "PINN training methods"),
                              *((s["id"], s["title"]) for s in refinement_sections)]),
              ("Reference", [("methods", "Methods and scoring")]))
    for label, items in groups:
        links = "".join(f'<a href="#{escape(key)}">{escape(name)}</a>' for key, name in items)
        nav.append(f'<div class="nav-group"><span>{escape(label)}</span>{links}</div>')
    options = "".join(f'<option value="{escape(key)}">{escape(name)}</option>'
                      for _, items in groups for key, name in items)
    training = (HERE / "cohort300_pinn_training.html").read_text(encoding="utf-8")
    if training.count("__PILOT__") != 1:
        raise ValueError("Expected one pilot workflow in the PINN training guide")
    content = (overview(model_sections, refinement_sections) + cohort300_cost.cost_view(costs)
               + training.replace("__PILOT__", pilot_training(db))
               + "".join(result_panel(s) for s in sections) + methods(db))
    template = (HERE / "cohort300_template.html").read_text(encoding="utf-8")
    for token, replacement in [("__NAV__", "".join(nav)), ("__OPTIONS__", options), ("__CONTENT__", content)]:
        if template.count(token) != 1:
            raise ValueError(f"Missing or repeated template marker {token}")
        template = template.replace(token, replacement)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".building.html")
    temp.write_text(template, encoding="utf-8")
    temp.replace(output)
    print(output, "·", sum(len(s["rows"]) for s in sections), "accuracy rows ·", len(costs), "timing rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=FULL_REPORT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.source, args.output)
