"""Publish frozen cross-domain inference and differentiable-solver tests on the 290 grid."""
import base64
import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from itertools import product

import numpy as np


DOMAINS = ("clean", "gaussian_noisy")
CROSS_KEYS = ("train_domain", "test_domain", "currents", "architecture", "seed")
JAX_KEYS = ("domain", "currents", "start")
TEXT_FIELDS = {*CROSS_KEYS, *JAX_KEYS, "checkpoint_sha256", "test_dataset_revision",
               "dataset_revision", "device", "status", "backend"} - {"currents", "seed"}
INT_FIELDS = {"currents", "seed", "n_test", "converged", "wall_capped", "no_valid_evaluation"}


def signed_csv(folder, protocol, name):
    data = (folder / (name + ".csv")).read_bytes()
    expected = protocol[name + "_sha256"]
    if hashlib.sha256(data).hexdigest() == expected:
        return data
    # Git may convert text files on checkout. Recover the signed byte sequence.
    lf = data.replace(b"\r\n", b"\n")
    for candidate in (lf, lf.replace(b"\n", b"\r\n")):
        if hashlib.sha256(candidate).hexdigest() == expected:
            return candidate
    raise ValueError(f"{folder.name}/{name}.csv differs from its completion record")


def typed_summary(raw):
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    for row in rows:
        for col, value in row.items():
            if col in TEXT_FIELDS or col.endswith("_sha256"):
                continue
            row[col] = None if value == "" else (int(value) if col in INT_FIELDS else float(value))
            if row[col] is not None and not np.isfinite(row[col]):
                raise ValueError(f"Nonfinite {col} in study summary")
    return rows


def material_groups(raw, columns):
    groups = defaultdict(list)
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        key = tuple(int(r[k]) if k in INT_FIELDS else r[k] for k in columns)
        groups[key].append(r)
    return groups


def cohort_scores(materials, expected, count, shared, d_column):
    by_id = {int(r["material_id"]): r for r in materials}
    if len(by_id) != len(materials) or set(by_id) != {r["id"] for r in expected}:
        raise ValueError("Material IDs differ from the declared test cohort")
    values = []
    for record in expected:
        r = by_id[record["id"]]
        indices = r["current_indices"]
        picks = json.loads(indices) if indices.startswith("[") else list(map(int, indices.split()))
        if picks != record["chosen"][:count]:
            raise ValueError(f"Wrong current selection for material {record['id']}")
        span = min(2., float(r["observed_c_max"])) - max(0., float(r["observed_c_min"]))
        values.append((float(r[d_column]), float(r["t_rmse"]), span))
    values = np.array(values)
    if not np.isfinite(values).all() or np.any(values[:, :2] < 0) or np.any(values[:, 2] <= 0):
        raise ValueError("Invalid material error or concentration interval")
    selections = {"all": values}
    for n in (300, 30, 8, 1):
        if n <= len(values):
            selections[str(n)] = values[:n]
    if set(shared) <= set(by_id):
        selections["6"] = values[[r["id"] in shared for r in expected]]
    result = {}
    for name, subset in selections.items():
        d, t, span = map(float, np.median(subset, axis=0))
        result[name] = dict(n=len(subset), D=d, t=t, observed_span=span)
    return result


def load_study(root, payload, is_cross, folder=None):
    if folder is None:
        folder = root / ("cross_domain_290_results" if is_cross else "jax290_results")
    path = folder / "protocol.json"
    if not path.is_file():
        return None
    protocol = json.loads(path.read_text(encoding="utf-8"))
    manifest = protocol
    if not is_cross:
        completion = folder / "completion_manifest.json"
        if not completion.exists():
            return None
        manifest = json.loads(completion.read_text(encoding="utf-8"))
        signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        if manifest["protocol_sha256"] != signature or protocol["observation_grid"] != [290, 151]:
            raise ValueError("Differentiable-solver run protocol mismatch")
    index = root/"corrected_noisy_results/material_index.npz"
    if protocol["material_index_sha256"] != hashlib.sha256(index.read_bytes()).hexdigest():
        raise ValueError("Study refers to a different material split")
    raw_summary, raw_materials = [signed_csv(folder, manifest, name) for name in ("summary", "materials")]
    rows = typed_summary(raw_summary)
    columns = CROSS_KEYS if is_cross else JAX_KEYS
    groups = material_groups(raw_materials, columns)
    summaries = {tuple(r[k] for k in columns)+(r["n_test"],): r for r in rows}
    if len(summaries) != len(rows) or set(groups) != {key[:-1] for key in summaries}:
        raise ValueError(f"{folder.name} has duplicate or unpaired results")
    if is_cross:
        required = set(product(DOMAINS, DOMAINS, (1, 3), ("fno", "conv_mlp"), (0, 1, 2), (300, 389)))
        if set(summaries) != required or protocol["grid"] != [290, 151]:
            raise ValueError("Incomplete 290-grid cross-domain study")
        if (protocol["domains"]["clean"]["dataset_revision"] != "original_clean" or
                protocol["domains"]["gaussian_noisy"]["dataset_revision"] != payload["corrected_noisy"]["revision"]):
            raise ValueError("Unrecognized target-domain revision")
    else:
        allowed = set(product(DOMAINS, (1, 3), ("center", "fno"), (300,)))
        if (not set(summaries) <= allowed or len(summaries) != manifest["completed_conditions"]
                or len(summaries)*300 != manifest["completed_fits"] or manifest["expected_conditions"] != len(allowed)):
            raise ValueError("Differentiable-solver completion manifest and cohorts differ")
        if protocol["domains"] != {"clean": "clean", "gaussian_noisy": "Corrected_noisy_data/290_151_noised"}:
            raise ValueError("Unexpected differentiable-solver observation source")
    for group, cases in groups.items():
        n = len(cases)
        row = summaries[group+(n,)]
        k = row["currents"]
        if is_cross:
            if n != 389 or row["test_dataset_revision"] != protocol["domains"][row["test_domain"]]["dataset_revision"]:
                raise ValueError("Incorrect cross-domain test cohort or revision")
            leaf = (root/"trained_models/grid_290x151"/row["train_domain"]/f"{k}_current"
                    /f"seed_{row['seed']}"/row["architecture"]/"manifest.json")
            manifest = json.loads(leaf.read_text(encoding="utf-8"))
            if row["checkpoint_sha256"] != manifest["checkpoint"]["sha256"]:
                raise ValueError(f"Unexpected trained checkpoint at {leaf}")
            if row["train_domain"] == row["test_domain"] and not 0 <= row["max_abs_theta_diff_vs_archive"] <= 5e-5:
                raise ValueError("Same-domain control differs from the archived predictions")
        elif any(r["protocol_sha256"] != signature for r in cases):
            raise ValueError("One or more differentiable-solver fits used a different protocol")
        else:
            row["shared_training_s"] = 0.
            if row["start"] == "fno":
                leaf = root/"trained_models/grid_290x151"/row["domain"]/f"{k}_current"/"seed_0/fno/manifest.json"
                trained = json.loads(leaf.read_text(encoding="utf-8"))
                row["shared_training_s"] = trained["timing"]["training_seconds"]
        subsets = cohort_scores(cases, payload["materials"][:n], k, payload["equal_budget"]["shared_ids"],
                                "D_error_pct" if is_cross else "D_pct")
        for label in (("all", "300") if is_cross else ("all",)):
            s = subsets[label]
            ref = summaries[group+(s["n"],)]
            if not np.allclose([s["D"], s["t"]], [ref["D_median_pct"], ref["t_median_rmse"]], rtol=1e-10, atol=1e-12):
                raise ValueError(f"Summary and individual scores differ for {group}")
        row["subsets"] = subsets
    study = dict(rows=rows, protocol=protocol, summary_csv=raw_summary.decode("utf-8"),
                 materials_gz=base64.b64encode(gzip.compress(raw_materials, compresslevel=6, mtime=0)).decode("ascii"))
    if not is_cross:
        study["completion_manifest"] = manifest
    return study


def primary_rows(study, is_cross):
    for r in study["rows"]:
        if "subsets" not in r or (is_cross and (r["seed"] != 0 or r["train_domain"] == r["test_domain"])):
            continue
        s = r["subsets"]["all"]
        if is_cross:
            slug = f"cross290_{r['architecture']}_trained_{r['train_domain']}"
            domain, family = r["test_domain"], "Supervised and TTT"
            revision = r["test_dataset_revision"]
            arm = f"{r['architecture']} trained on {r['train_domain']}, tested on {domain}, seed 0"
            fields = dict(fit_s_per_material=r["inference_s_per_material"], pipeline_s_per_material=r["inference_s_per_material"],
                          initialization_s_per_material=0., shared_training_s=r["train_s"], validation_search_s=0.,
                          budget="100 source epochs", result_path="cross_domain_290_results/summary.csv",
                          input_sha256=study["protocol"]["domains"][domain]["archive_sha256"])
        else:
            slug = f"jax290_lbfgsb_{r['start']}"
            domain, family = r["domain"], "Numerical optimization"
            revision = r.get("dataset_revision") or ("original_clean" if domain == "clean" else "corrected_grid_native_v1")
            arm = f"JAX L-BFGS-B from {r['start']}"
            protocol = study["protocol"]
            fields = dict(fit_s_per_material=r["mean_fit_s"], initialization_s_per_material=r["mean_FNO_inference_s"],
                          pipeline_s_per_material=r["mean_fit_s"]+r["mean_FNO_inference_s"],
                          shared_training_s=r["shared_training_s"], validation_search_s=0.,
                          initialization_grid="290x151" if r["start"] == "fno" else "",
                          budget=f"{protocol['maxiter']} iterations, {protocol['maxfun']} calls",
                          result_path="jax290_results/summary.csv")
        entry = dict(domain=domain, currents=r["currents"], method=slug, family=family, arm=arm, n_test=s["n"],
                     D_median_pct=s["D"], t_median_rmse=s["t"], median_observed_c_span=s["observed_span"],
                     observation_grid="290x151", dataset_revision=revision, device=study["protocol"].get("device", ""), **fields)
        if matched := r["subsets"].get("6"):
            entry.update(matched6_D_median_pct=matched["D"], matched6_t_median_rmse=matched["t"],
                         matched6_median_observed_c_span=matched["observed_span"])
        yield entry


def attach(root, payload, jax_results=None):
    added = []
    branch_path = root / "zirong_jax_results/summary.json"
    if branch_path.is_file():
        payload["zirong_jax290"] = json.loads(branch_path.read_text(encoding="utf-8"))
    branch = payload.get("zirong_jax290")
    if branch:
        for row in branch["rows"]:
            if row["scope"] not in {"benchmark300", "benchmark_subset"}:
                continue
            multistart = row["protocol"] == "multistart"
            start = "center_2random" if multistart else row["start"].lower()
            added.append(dict(domain=row["domain"], currents=row["currents"],
                              method=f"zirong_jax290_{row['protocol']}_{start}", family="Numerical optimization",
                              arm=f"Zirong-JAX · {row['start']} · {290 if multistart else 580} solver cells",
                              n_test=row["n"], intended_n_test=300, observation_grid="290x151",
                              initialization_grid="290x151" if start == "fno" else "",
                              D_median_pct=row["D_median_pct"], t_median_rmse=row["t_median_rmse"],
                              median_observed_c_span=row["median_observed_c_span"], fit_s_per_material=row["seconds_mean"],
                              budget="3 starts × 300 iterations" if multistart else "150 iterations, 220 calls",
                              device="CPU", dataset_revision=("original_clean" if row["domain"] == "clean"
                                                             else payload["corrected_noisy"]["revision"]),
                              result_path="zirong_jax_results/summary.json"))
    for key in ("cross290", "jax290"):
        previous = payload.get(key)
        study = load_study(root, payload, key == "cross290", jax_results if key == "jax290" else None) or previous
        if study:
            if previous and key == "jax290":
                def arms(rows):
                    return {tuple(r[k] for k in JAX_KEYS) for r in rows}
                if not arms(previous["rows"]) <= arms(study["rows"]):
                    raise ValueError("The latest completion record would remove published solver runs")
            payload[key] = study
            added.extend(primary_rows(study, key == "cross290"))
    if not added:
        return
    revision = payload["corrected_noisy"]
    reader = csv.DictReader(io.StringIO(revision["all_accuracy_csv"]))
    old = [r for r in reader if not r["method"].startswith(("cross290_", "jax290_", "zirong_jax290_"))]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=reader.fieldnames)
    writer.writeheader()
    writer.writerows(old)
    writer.writerows(added)
    revision["all_accuracy_csv"] = buffer.getvalue()
