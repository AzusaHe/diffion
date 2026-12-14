"""Measured cost and optimizer schedules for the PINNs shown in the cohort report."""
import csv
import io
import json
from math import isclose

if __package__:
    from .cohort300_pinn_plots import ARCHIVED_START, BINNED_METHODS, pinn_cards
    from .cohort300_refinement import DOMAINS, HERE, METHODS, STARTS, valid_revision
    from .equal_budget_report import STAGES
else:
    from cohort300_pinn_plots import ARCHIVED_START, BINNED_METHODS, pinn_cards
    from cohort300_refinement import DOMAINS, HERE, METHODS, STARTS, valid_revision
    from equal_budget_report import STAGES


STAGE_LABELS = {"ttt": "TTT (AdamW)", "field_prefit": "field prefit", "physics_warmup": "physics warmup",
                "joint": "joint", "material_only": "properties only", "correction": "correction"}


def read_metadata(path):
    return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))


def fine_budget(method, stages, warm_steps):
    schedule = {"joint": 500} if method == "standard" else {"field_prefit": 236, "joint": 139, "correction": 125}
    if stages != schedule or warm_steps not in (0, 150):
        raise ValueError(f"Unexpected fine-grid optimizer schedule for {method}")
    phases = ", ".join(f"{steps} {STAGE_LABELS[key]}" for key, steps in schedule.items())
    budget = f"500 PINN updates (Adam) · {phases}"
    return budget + (f" · plus {warm_steps} upstream TTT updates (AdamW)" if warm_steps else "")


def fine_timer(start, method):
    scope = "PINN fit timed on 300 materials, one at a time."
    if start != "center":
        scope += " Includes the saved initializer’s mean test time over 389 materials."
    if method != "standard":
        scope += " Each correction includes its shared prefit, joint stage and correction setup."
    return scope


def cost_row(method, grid, domain, count, condition, budget, hardware, n, seconds, shared, tuning, scope,
             d_error, t_error, t_relative):
    return dict(family="PINN refinement", method=method, grid=grid, domain=DOMAINS[domain], currents=count,
                condition=condition, budget=budget, device=hardware, n=n, seconds=float(seconds), sd=None,
                shared_s=float(shared), shared_sd=None, setup_s=float(tuning), setup_sd=None, timed=scope,
                d_error=float(d_error), t_error=float(t_error), t_relative=float(t_relative))


def fine_rows(db, expected, archived, relative_by_archive):
    protocol = read_metadata(HERE / "pinn290_refinement_results/protocol")
    if protocol["optimizer"]["type"] != "Adam":
        raise ValueError("Unexpected 290-grid PINN optimizer")
    # The campaign protocol records the hardware even when individual traces only say CUDA.
    device = "NVIDIA GeForce RTX 4090" if "RTX 4090" in protocol["timing"] else None
    for r in db["transport290"]["rows"]:
        if r["experiment"] != "PINN" or not valid_revision(r):
            continue
        method, start = r["method"], r["start"]
        md = read_metadata(HERE / r["result"])
        if (r["observation_grid"] != "290x151" or r["n_test"] != len(expected) or md["total_updates"] != 500
                or md["warm_start_ttt_updates"] != r["ttt_updates"] or r["pinn_updates"] != 500
                or not isclose(md["test_s"] / r["n_test"], r["fit_s_per_material"])):
            raise ValueError(f"Unexpected cohort, budget or recorded time for {r['result']}")
        scope = fine_timer(start, method)
        hardware = device if r["device"] == "cuda" and device else r["device"]
        anchor = "own start" if r["anchor"] else "off"
        scores = r["subsets"]["300"]
        yield cost_row(METHODS[method], "290 × 151", r["domain"], r["currents"],
                       f"{STARTS[start]} start · curve anchor {anchor}", fine_budget(method, md["stages"], r["ttt_updates"]),
                       hardware, len(expected), r["pipeline_s_per_material"], r["shared_training_s"], r["validation_search_s"],
                       scope, scores["D"], scores["t"], relative_by_archive[r["result"]][0])

    for method, count, d_error, t_error, seconds in archived:
        folder = "fine_cv_correction_w001_results" if method == "correction_w001" else "fine_cv_double_500_300_results"
        stem = f"{folder}/clean__{count}__{method}_fno_ttt"
        md = read_metadata(HERE / stem)
        start = read_metadata(HERE / "results" / f"clean__{count}__fno_ttt")
        if (md["n_test"] != len(expected) or md["total_updates"] != 500 or start["n_test"] != 389
                or not isclose(md["test_s"] / len(expected) + start["test_s"] / start["n_test"], seconds)):
            raise ValueError("Archived clean PINN timer does not match its source")
        yield cost_row(METHODS[method], "290 × 151", "clean", count, f"{ARCHIVED_START} · curve anchor off",
                       fine_budget(method, md["stages"], md["archived_ttt_updates"]), md["gpu"], len(expected),
                       seconds, start["train_s"], start["tune_s"], fine_timer("fno_ttt", method),
                       d_error, t_error, relative_by_archive[stem][0])


def pilot_rows(db, expected, relative_by_archive):
    shared = db["equal_budget"]["shared_ids"]
    if len(shared) != 6 or shared != list(expected)[:6]:
        raise ValueError("Unexpected matched 20-grid pilot cohort")
    for r in csv.DictReader(io.StringIO(db["equal_budget"]["csv"])):
        if r["family"] != "PINN refinement" or r["observation_grid"] != "20x13" or int(r["budget"]) != 1000:
            continue
        domain, slug, arm, count = r["domain"], r["method"], r["arm"], int(r["currents"])
        start = "center" if slug.endswith("_center") else "fno_ttt"
        method = slug.removeprefix("pinn_").removesuffix("_" + start)
        stem = r["result_path"] or f"equal_budget_results/{domain}__{count}__{slug}__{arm}"
        md = read_metadata(HERE / stem)
        n_timed = int(r["n_test"])
        stages = {k: int(r[k + "_updates"]) for k in STAGES if int(r[k + "_updates"])}
        if (not valid_revision(r) or arm not in ("control", "slopes") or sum(stages.values()) != 1000
                or stages != {k: v for k, v in md["stages"].items() if v} or md.get("mixed_stages")
                or (stages.get("ttt", 0) != (150 if start == "fno_ttt" else 0))
                or md["material_ids"] != list(expected)[:n_timed] or not set(shared) <= set(md["material_ids"])
                or not isclose(md["test_s"] / n_timed, float(r["fit_s_per_material"]))):
            raise ValueError(f"Unrecognized or inconsistent 20-grid timing record: {stem}")
        group, variant = BINNED_METHODS[method]
        detail = ", ".join(f"{steps} {STAGE_LABELS[key]}" for key, steps in stages.items())
        scope = f"PINN batch elapsed time divided by {n_timed} fitted materials."
        if md["solver_prefit"]:
            scope += " Includes the forward solve used for field prefit."
        if start == "fno_ttt":
            init_n = 389 if domain == "clean" else n_timed
            scope += f" Includes the initializer’s mean time over {init_n} materials."
        yield cost_row(f"{group} · {variant}", "20 × 13", domain, count,
                       f"{STARTS[start]} start · observed field slope loss {'on' if arm == 'slopes' else 'off'}",
                       f"1,000 total updates · Adam for PINN · {detail}", r["device"], len(shared),
                       r["pipeline_s_per_material"], r["shared_training_s"], r["validation_search_s"], scope,
                       r["matched6_D_median_pct"], r["matched6_t_median_rmse"], relative_by_archive[stem][0])


def pinn_cost_rows(db, expected, archived, relative_by_archive=None):
    """Return matched-cohort rows and pilot rows with their original timing denominators."""
    if relative_by_archive is None:
        relative_by_archive = pinn_cards(db, expected, archived)["relative_by_archive"]
    return [*fine_rows(db, expected, archived, relative_by_archive), *pilot_rows(db, expected, relative_by_archive)]
