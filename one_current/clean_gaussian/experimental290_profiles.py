"""Render the measured and simulated concentration snapshots by experimental cell."""

from html import escape
from itertools import groupby

import numpy as np

if __package__:
    from .experimental290_figures import field_plot
else:
    from experimental290_figures import field_plot


def build_profile_grid(case_rows, results_dir, key_for_row, default_key):
    """Group the selected fit's measured-pixel replays by cell and current step."""
    cells = []
    for cell, steps in groupby(case_rows, key=lambda pair: pair[0]["cell"]):
        sections = []
        for case, rows in steps:
            profiles = []
            for row in rows:
                key = key_for_row(row)
                label = row["method"]
                if row["start"] != "direct":
                    label += f" from {row['start']}"
                with np.load(results_dir / row["profile"], allow_pickle=False) as replay:
                    observed = replay["observed_m"]
                    predicted = replay["prediction_m"]
                    np.testing.assert_allclose(np.sqrt(np.mean((predicted - observed) ** 2)),
                                               row["rmse_m"], rtol=1e-8, atol=1e-12)
                    np.testing.assert_allclose(replay["fit_rmse_m"], row["rmse_m"])
                    image = field_plot(label, replay["times_s"], replay["measured_positions_nd"],
                                       observed, predicted)
                    lowest = float(predicted.min())
                caution = (f'<p class="caution">The simulated concentration reaches '
                           f'<strong>{lowest:.2f} mol/L</strong>, below the physical limit of zero.</p>'
                           if lowest < 0 else "")
                visibility = "" if key == default_key else " hidden"
                profiles.append(f'<div data-profile="{escape(key, quote=True)}"{visibility}>'
                                f'{image}{caution}</div>')
            density = case["signed_current_density_mA_cm2"]
            sections.append(f'<section class="profile-step" data-step="{escape(case["case_id"])}">'
                            f'<h4>Step {case["step"]} · {density:+.3f} mA/cm²</h4>'
                            f'{"".join(profiles)}</section>')
        cells.append(f'<article class="cell-profiles" data-cell="{escape(cell)}">'
                     f'<h3>Cell {escape(cell)}</h3>{"".join(sections)}</article>')
    return f'<div class="cell-grid">{"".join(cells)}</div>'
