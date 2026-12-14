"""Recompute the one-current Appendix J summaries from the accompanying CSVs."""

import csv
from collections import Counter, defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_group(summary, group, pairs):
    n = int(summary["n"])
    require(len(group) == len({r["material_id"] for r in group}) == n, summary)
    for key, column in pairs.items():
        values = [float(r[column]) for r in group]
        require(all(isfinite(x) and x >= 0 for x in values), (summary, key))
        actual = median(values)
        require(isclose(actual, float(summary[key]), abs_tol=1e-8), (summary, key, actual))


def check_matched(folder):
    def key(row):
        return row["data"], row["start"], row["anchor"], row["finish"]

    runs = read(folder / "native_290_summary.csv")
    groups = defaultdict(list)
    selected = {}
    for row in read(folder / "native_290_by_material.csv"):
        groups[key(row)].append(row)
        current = row["selected_current_index"]
        require(selected.setdefault(row["material_id"], current) == current, row)
        require(0 <= float(row["observed_low_M"]) < float(row["observed_high_M"]) <= 6, row)
    require(len(selected) == 300, "Unexpected matched cohort")
    require(len(groups) == len(runs) == 60 and set(groups) == set(map(key, runs)), "Missing run")
    require(Counter(r["data"] for r in runs) == {"clean": 32, "gaussian_noisy": 28}, "Bad split")
    metrics = ("D0_pct", "t0_RMSE", "D_pct", "t_RMSE", "t_relative_pct")
    pairs = {k: k for k in metrics}
    pairs["median_fit_s"] = "fit_s"
    for run in runs:
        require(run["currents"] == "1" and run["n"] == "300" and run["adam_steps"] == "500", run)
        require(int(run["ttt_steps"]) == (150 if "TTT" in run["start"] else 0), run)
        group = groups[key(run)]
        check_group(run, group, pairs)
        wins = sum(
            float(r["D_pct"]) < float(r["D0_pct"]) and float(r["t_RMSE"]) < float(r["t0_RMSE"])
            for r in group
        )
        require(wins == int(run["both_below_start"]), (run, wins))
    return selected


def check_expanded(folder, selected):
    groups = defaultdict(list)
    all_selected = dict(selected)
    for row in read(folder / "expanded_by_material.csv"):
        mid, current = row["material_id"], row["selected_current_index"]
        require(row["benchmark300"] == str(int(mid in selected)), row)
        require(all_selected.setdefault(mid, current) == current, row)
        groups[row["start"], row["method"], 389].append(row)
        if mid in selected:
            groups[row["start"], row["method"], 300].append(row)
    summaries = read(folder / "expanded_test_sets.csv")
    keys = {(r["start"], r["method"], int(r["n"])) for r in summaries}
    require(len(all_selected) == 389 and len(groups) == len(summaries) == 18 and set(groups) == keys,
            "Unexpected expanded cohort")
    pairs = {key: key for key in ("D_pct", "t_RMSE", "t_relative_pct")}
    pairs["median_s"] = "time_s"
    for r in summaries:
        require(r["currents"] == "1", r)
        check_group(r, groups[r["start"], r["method"], int(r["n"])], pairs)


def verify(folder=HERE):
    selected = check_matched(folder)
    check_expanded(folder, selected)
    pilots = read(folder / "test_pilots.csv")
    counts = Counter((r["grid"], r["n_scored"], r["n_timed"]) for r in pilots)
    require(counts == {
        ("20x13", "6", "8"): 32, ("20x13", "6", "6"): 32,
        ("290x151", "8", "8"): 36, ("40x104", "8", "8"): 4,
        ("40x26", "8", "8"): 4, ("native", "6", "6"): 1,
    } and all(r["currents"] == "1" for r in pilots), "Unexpected pilot coverage")
    require(len(read(folder / "method_budgets.csv")) == 8, "Missing budget row")
    print("Checked 60 matched and 18 expanded summaries against 18,000 and 3,501 rows.")
    print("Checked coverage of 109 pilot summaries and 8 method budgets.")


if __name__ == "__main__":
    verify()
