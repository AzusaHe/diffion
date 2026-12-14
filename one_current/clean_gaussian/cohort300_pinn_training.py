"""Render the small-grid PINN training schedules from the archived pilot runs."""
import csv
import io
from html import escape

if __package__:
    from .cohort300_pinn_plots import BINNED_METHODS
    from .equal_budget_report import STAGES
else:
    from cohort300_pinn_plots import BINNED_METHODS
    from equal_budget_report import STAGES


PILOT_WORKFLOWS = {
    "Standard": ("Standard", "Train the fields and eight material coefficients jointly from the start. "
                 "The pilot tested a concentration network alone and a pair of concentration and velocity networks."),
    "Staged": ("Staged", "Fit the concentration data, then warm up the fields with data and physics while holding "
               "the coefficients fixed. Release the coefficients for the joint fit. Each field architecture "
               "was tested with physics weight 1 and 100."),
    "Data-first": ("Data-first", "Fit concentration and reconstructed velocity with coefficients fixed. "
                   "Then update both field networks and the coefficients jointly."),
    "Two-stage": ("Two-stage · frozen fields", "Fit concentration and reconstructed velocity. Freeze both fields "
                  "and use the physics loss to update only the material coefficients."),
    "Data-first + corr.": ("Data-first + correction", "Fit the observed fields, then update fields and coefficients "
                           "jointly. Freeze the base fields and train additive corrections and coefficients with "
                           "observation weight 0.01."),
    "Solver + corr.": ("Solver + correction", "Simulate the fields at the starting coefficients and fit the base "
                       "networks to that simulation. Freeze the base and fit additive corrections and coefficients "
                       "against observations and physics. The final observation weight was 0.01 or 1."),
}
PHASE_NAMES = {"ttt": "TTT", "field_prefit": "field prefit", "physics_warmup": "physics warmup",
               "joint": "joint fit", "material_only": "coefficients only", "correction": "correction"}


def pilot_training(data):
    """Show the shared phase allocation across domains and currents for each pilot method."""
    schedules = {}
    for row in csv.DictReader(io.StringIO(data["equal_budget"]["csv"])):
        if row["family"] != "PINN refinement" or row["observation_grid"] != "20x13" or row["budget"] != "1000":
            continue
        name = row["method"].removeprefix("pinn_")
        start = "center" if name.endswith("_center") else "fno_ttt"
        method = name.removesuffix("_" + start)
        # The accuracy figure groups both finishes under Data-first; their training schedules differ.
        workflow = "Data-first + corr." if method == "data_correction" else BINNED_METHODS[method][0]
        updates = tuple(int(row[phase + "_updates"]) for phase in STAGES)
        if sum(updates) != 1000 or schedules.setdefault((workflow, start), updates) != updates:
            raise ValueError(f"Inconsistent pilot schedule for {workflow} and {start}")

    rows = []
    for workflow, (name, description) in PILOT_WORKFLOWS.items():
        cells = []
        for start in ("center", "fno_ttt"):
            updates = schedules.get((workflow, start))
            if updates is None:
                cells.append("—")
                continue
            cells.append("<br>".join(f"{steps:,} {PHASE_NAMES[phase]}" for phase, steps in zip(STAGES, updates) if steps))
        rows.append(f'<tr><th scope="row">{escape(name)}</th><td>{escape(description)}</td>'
                    f'<td>{cells[0]}</td><td>{cells[1]}</td></tr>')
    return f"""<section aria-labelledby="pilot-training-heading">
      <h3 id="pilot-training-heading">20 × 13 pilot · six matched materials</h3>
      <p>Each clean or corrected-Gaussian fit used one or three currents and 1,000 optimizer updates per material.
      A center start spends all 1,000 on the PINN (Adam). An FNO + TTT start spends 150 on adaptation (AdamW)
      and 850 on the PINN. The two correction workflows used the FNO + TTT start.</p>
      <div class="table-scroll" role="region" aria-label="20 × 13 pilot training schedules" tabindex="0">
      <table class="pinn-pilot-table"><caption class="sr-only">PINN stages in training order, with update counts per material</caption>
      <thead><tr><th scope="col">Method</th><th scope="col">What is trained</th><th scope="col">Center start</th>
      <th scope="col">FNO + TTT start</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
      <p><b>Field supervision.</b> The concentration-only architecture derives velocity from the concentration field
      and the trial material properties. In the Standard and Staged workflows, the field-value loss uses concentration,
      including when velocity has its own network. Data-first, Frozen fields, and the correction workflows also use
      reconstructed velocity values.</p>
      <p><b>Observed slope loss.</b> Each two-network variant was tested with slope loss off and on.
      The added loss compares spatial differences between adjacent bins of predicted and observed concentration
      and reconstructed velocity. For Solver + correction it applies in the correction stage.
      The separate derivative-input FNO study supplies derivatives to the inverse model when predicting its start.</p>
      <p><a href="#pinn20">View the six-material pilot results</a></p></section>"""
