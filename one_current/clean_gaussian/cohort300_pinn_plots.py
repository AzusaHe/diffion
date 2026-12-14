"""Build PINN figure data for the full cohort and the separately labeled binned pilot."""
import csv
import io
import json
from collections import defaultdict
from math import isfinite
from statistics import median

import numpy as np

if __package__:
    from .cohort300_metrics import relative_t_error
    from .cohort300_refinement import DOMAINS, HERE, STARTS, archived_pinns, valid_revision
    from .report import errors
else:
    from cohort300_metrics import relative_t_error
    from cohort300_refinement import DOMAINS, HERE, STARTS, archived_pinns, valid_revision
    from report import errors


FINE_METHODS = {
    "standard": ("Joint training", "Standard c and v"),
    "correction_w001": ("Data-first + corr.", "w = 0.01"),
    "correction_w1": ("Data-first + corr.", "w = 1"),
    "correction_w100": ("Data-first + corr.", "w = 100"),
}
BINNED_METHODS = {
    "standard_c": ("Standard", "c"),
    "standard_cv": ("Standard", "c and v"),
    "staged_c_w1": ("Staged", "c · w = 1"),
    "staged_c_w100": ("Staged", "c · w = 100"),
    "staged_cv_w1": ("Staged", "c and v · w = 1"),
    "staged_cv_w100": ("Staged", "c and v · w = 100"),
    "data_first": ("Data-first", "Joint finish"),
    "data_correction": ("Data-first", "With correction"),
    "frozen": ("Two-stage", "Frozen fields"),
    "solver_correction": ("Solver + corr.", "wᴅ = 0.01"),
    "solver_correction_weight1": ("Solver + corr.", "wᴅ = 1"),
}
ARCHIVED_START = "FNO + TTT (20 × 13 initializer)"


def record(facets, filters, method, count, d, t, rel, d0, t0, rel0):
    if not all(isfinite(value) and value >= 0 for value in (d, t, rel, d0, t0, rel0)):
        raise ValueError(f"Invalid property score for {filters} and {method}")
    pair = facets[filters].setdefault(method, {})
    if count not in (1, 3) or count in pair:
        raise ValueError(f"Duplicate or unexpected current count for {filters} and {method}")
    pair[count] = {"d": (float(d), None), "t": (float(t), None), "t_relative": (float(rel), None),
                   "initial": {"d": float(d0), "t": float(t0), "t_relative": float(rel0)}}


def plot_cards(facets, methods, filter_names, heading, note, n):
    cards = []
    start_order = ["Center", "FNO", "FNO + TTT", "Derivative-input FNO", ARCHIVED_START]
    for filters in sorted(facets, key=lambda f: (f[0], start_order.index(f[1]), f[2] != "Off")):
        conditions = facets[filters]
        unknown = set(conditions).difference(methods)
        if unknown:
            raise ValueError(f"Unrecognized PINN figure methods for {filters}: {sorted(unknown)}")
        series = []
        for method, (group, label) in methods.items():
            if method not in conditions:
                continue
            pair = conditions[method]
            if set(pair) != {1, 3}:
                raise ValueError(f"Incomplete one- and three-current PINN pair for {filters} and {method}")
            series.append(dict(group=group, label=label, values=pair))
        cards.append(dict(heading=heading, note=note, filters=dict(zip(filter_names, filters)),
                          series=series, cohort_n=n))
    return cards


def score_medians(theta, truth, lo, hi):
    d, t = errors(theta, truth, lo, hi)
    rel = relative_t_error(t, truth, lo, hi)
    return median(d), median(t), median(rel)


def fine_scores(path, expected, count, truth):
    with np.load(path, allow_pickle=False) as fit:
        np.testing.assert_array_equal(fit["ids"], list(expected))
        np.testing.assert_array_equal(fit["current_indices"], [v[:count] for v in expected.values()])
        lo, hi = fit["lo"], fit["hi"]
        return (*score_medians(fit["theta"], truth, lo, hi), *score_medians(fit["theta0"], truth, lo, hi))


def fine_cards(db, expected, archived, relative_by_archive):
    facets = defaultdict(dict)
    truth = [r["truth"] for r in db["materials"][:300]]
    for r in db["transport290"]["rows"]:
        if r["experiment"] != "PINN" or not valid_revision(r):
            continue
        count = r["currents"]
        if r["observation_grid"] != "290x151" or r["pinn_updates"] != 500 or r["n_test"] != len(expected):
            raise ValueError("Unexpected 290-grid PINN cohort or budget")
        d, t, rel, d0, t0, rel0 = fine_scores((HERE / r["result"]).with_suffix(".npz"), expected, count, truth)
        scored = r["subsets"]["300"]
        np.testing.assert_allclose([d, t, d0, t0], [scored[k] for k in ("D", "t", "baseline_D", "baseline_t")],
                                   rtol=1e-10, atol=1e-12)
        filters = (DOMAINS[r["domain"]], STARTS[r["start"]], "Own start" if r["anchor"] else "Off")
        record(facets, filters, r["method"], count, d, t, rel, d0, t0, rel0)
        relative_by_archive[r["result"]] = (rel, rel0)

    for method, count, d, t, _ in archived:
        folder = "fine_cv_correction_w001_results" if method == "correction_w001" else "fine_cv_double_500_300_results"
        stem = f"{folder}/clean__{count}__{method}_fno_ttt"
        de, te, rel, d0, t0, rel0 = fine_scores((HERE / stem).with_suffix(".npz"), expected, count, truth)
        np.testing.assert_allclose([de, te], [d, t], rtol=1e-10, atol=1e-12)
        record(facets, ("Clean", ARCHIVED_START, "Off"), method, count, d, t, rel, d0, t0, rel0)
        relative_by_archive[stem] = (rel, rel0)
    return plot_cards(facets, FINE_METHODS, ("Observations", "Start", "Curve anchor"),
                      "PINN fits on 290 × 151 observations",
                      "Each point is a median over 300 matched materials after 500 PINN updates. "
                      "The archived 20 × 13 FNO + TTT start uses those smaller inputs for initialization only.", 300)


def binned_cards(db, expected, relative_by_archive):
    facets = defaultdict(dict)
    shared = db["equal_budget"]["shared_ids"]
    if shared != list(expected)[:6]:
        raise ValueError("Binned pilot does not identify the six shared test materials")
    by_material = {r["id"]: r for r in db["materials"]}
    prep = db["corrected_noisy"]["preparation"]["20"]
    clean_warm = {}
    for count in (1, 3):
        with np.load(HERE / "results" / f"clean__{count}__fno_ttt.npz", allow_pickle=False) as z:
            clean_warm[count] = {key: z[key][:8] for key in ("ids", "theta", "lo", "hi")}
    for r in csv.DictReader(io.StringIO(db["equal_budget"]["csv"])):
        if r["family"] != "PINN refinement" or r["observation_grid"] != "20x13" or int(r["budget"]) != 1000:
            continue
        if not valid_revision(r):
            raise ValueError("Unexpected data revision in the 20-grid comparison")
        count, slug, arm = int(r["currents"]), r["method"], r["arm"]
        start = "center" if slug.endswith("_center") else "fno_ttt"
        method = slug.removeprefix("pinn_").removesuffix("_" + start)
        if method not in BINNED_METHODS or arm not in ("control", "slopes"):
            raise ValueError(f"Unrecognized 20-grid condition {slug} / {arm}")
        stem = r["result_path"] or f"equal_budget_results/{r['domain']}__{count}__{slug}__{arm}"
        path = HERE / stem
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if r["domain"] == "gaussian_noisy" and (metadata["source_grid"] != [20, 13]
                or r["input_sha256"] != prep["input_sha256"] or metadata["input_sha256"] != prep["input_sha256"]):
            raise ValueError(f"Mismatched corrected input for {slug}")
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as fit:
            ids = fit["ids"].tolist()
            if len(ids) != int(r["n_test"]) or ids != list(expected)[:len(ids)] or not set(shared) <= set(ids):
                raise ValueError("Unexpected material cohort in a binned PINN run")
            np.testing.assert_array_equal(fit["current_indices"], [expected[mid][:count] for mid in ids])
            np.testing.assert_array_equal(fit["total_updates"], [1000] * len(ids))
            selected = [ids.index(mid) for mid in shared]
            truth = [by_material[mid]["truth"] for mid in shared]
            lo, hi = fit["lo"][selected], fit["hi"][selected]
            if r["domain"] == "gaussian_noisy":
                theta0 = fit["theta0"][selected]
            elif start == "center":
                theta0 = np.full((len(shared), 8), 0.5)
            else:
                # equal_budget_binned.prepare clips this saved clean TTT prediction before the first PINN step.
                warm = clean_warm[count]
                np.testing.assert_array_equal(warm["ids"][selected], shared)
                np.testing.assert_array_equal(warm["lo"][selected], lo)
                np.testing.assert_array_equal(warm["hi"][selected], hi)
                theta0 = np.clip(warm["theta"][selected], 1e-5, 1 - 1e-5)
            d0, t0, rel0 = score_medians(theta0, truth, lo, hi)
            d, t, rel = score_medians(fit["theta"][selected], truth, lo, hi)
        np.testing.assert_allclose([d, t], [float(r["matched6_D_median_pct"]), float(r["matched6_t_median_rmse"])],
                                   rtol=1e-10, atol=1e-12)
        filters = (DOMAINS[r["domain"]], STARTS[start], "Off" if arm == "control" else "Observed field slopes")
        record(facets, filters, method, count, d, t, rel, d0, t0, rel0)
        relative_by_archive[stem] = (rel, rel0)
    return plot_cards(facets, BINNED_METHODS, ("Observations", "Start", "Derivative loss"),
                      "PINN pilot on 20 × 13 observations",
                      "Each point is the median on the same six eligible pilot materials. Two of the eight materials "
                      "have only the initial frame in the one-current corrected data. Each fit has 1,000 total "
                      "updates, including 150 TTT updates when that start is used.", len(shared))


def compare_domains(cards):
    """Align domains by start, training settings and method before plotting."""
    slices = defaultdict(dict)
    for card in cards:
        filters = card["filters"]
        key = (filters["Start"], filters.get("Curve anchor", "Off"), filters.get("Derivative loss"))
        domain = filters["Observations"]
        if domain in slices[key]:
            raise ValueError(f"Duplicate PINN figure input for {key} and {domain}")
        slices[key][domain] = card

    views = {}
    for (start, anchor, derivative), inputs in slices.items():
        source = next(iter(inputs.values()))
        view = views.setdefault((start, anchor), dict(
            heading=source["heading"], cohort_n=source["cohort_n"], note=source["note"],
            filters={"Start": start, "Curve anchor": anchor}))
        expected_domains = {"Clean"} if start == ARCHIVED_START else set(DOMAINS.values())
        series = {}
        for domain, card in inputs.items():
            for row in card["series"]:
                key = (row["group"], row["label"])
                entry = series.setdefault(key, dict(group=key[0], label=key[1], domains={}))
                if domain in entry["domains"] or card["cohort_n"] != view["cohort_n"]:
                    raise ValueError(f"Unmatched PINN cohorts for {start}, {anchor}, {key}")
                entry["domains"][domain] = row["values"]
        for entry in series.values():
            if set(entry["domains"]) != expected_domains:
                raise ValueError(f"Incomplete clean and corrected Gaussian pairing for {start}, {entry['label']}")
        if derivative is None:
            view["series"] = list(series.values())
        else:
            heading = "Derivative loss off" if derivative == "Off" else "Observed field derivative loss"
            view.setdefault("panels", []).append(dict(heading=heading, series=list(series.values())))
        if start == ARCHIVED_START:
            view["note"] += " This archived start was evaluated on clean observations only."
    return list(views.values())


def pinn_cards(db, expected, archived=None):
    if archived is None:
        archived = archived_pinns(expected)
    relative_by_archive = {}
    fine = fine_cards(db, expected, archived, relative_by_archive)
    pilot = binned_cards(db, expected, relative_by_archive)
    return {"pinn290": compare_domains(fine), "pinn20": compare_domains(pilot), "pinn20_table": pilot,
            "relative_by_archive": relative_by_archive}
