"""Score 290-grid test-time adaptation, derivative inputs and PINN refinements."""
import base64
import csv
import gzip
import io
import json
import re
from pathlib import Path

import numpy as np


PINN_METHODS = {"standard": "Standard PINN", "correction_w001": "Data-first + correction (w = 0.01)",
                "correction_w1": "Data-first + correction (w = 1)", "correction_w100": "Data-first + correction (w = 100)"}
STARTS = {"center": "Center", "fno": "FNO", "fno_ttt": "FNO + TTT", "fno_derivatives": "Derivative-input FNO"}
FAMILIES = {"fno": "FNO", "conv_mlp": "CNN-MLP"}
PREFIX = "transport290_"
ARCHIVED_PINN = "grid290_cv_wide500_n300_"


def archived_pinn_slots():
    """Order of the published 300-material controls, including the later w=0.01 study."""
    return [(count, method, start) for methods in (("standard", "correction_w1", "correction_w100"), ("correction_w001",))
            for count in (1, 3) for method in methods for start in ("center", "fno_ttt")]


def merge_accuracy(payload, accuracy, replacements):
    """Keep historical arms at their existing positions and put native results in their matched slots."""
    previous = csv.DictReader(io.StringIO(payload["corrected_noisy"]["all_accuracy_csv"]))
    grids = {str(width): f"{width}x{frames}" for width, frames in payload["grid_comparison"]["grids"]}
    retained, controls = [], {}
    slots = archived_pinn_slots()
    archived_names = {(count, ARCHIVED_PINN + method + "_" + start): (count, method, start)
                      for count, method, start in slots}
    for row in previous:
        name = row["method"]
        if name.startswith(PREFIX):
            continue
        if name.startswith("grid290_"):
            row["observation_grid"] = "290x151"
            if name.startswith("grid290_cv_") and name.endswith("_fno_ttt"):
                row["initialization_grid"] = "20x13"
        elif match := re.fullmatch(r"(?:conv_mlp|fno)_grid(\d+)", name):
            row["observation_grid"] = grids[match[1]]
        elif name in ("mlp", "fno", "mlp_ttt", "fno_ttt"):
            row["observation_grid"] = "20x13"
            if name.endswith("_ttt"):
                row["initialization_grid"] = "20x13"
        slot = archived_names.get((int(row["currents"]), name))
        if slot and row["domain"] == "clean" and row["n_test"] == "300":
            controls[slot] = row
        else:
            retained.append(row)
    controls.update(replacements)
    replaced = {(row["domain"], row["currents"], row["method"]) for row in replacements.values()}
    # These controls were appended after the earlier cohorts. Reconstructing their slots
    # also preserves publication order when rebuilding a payload with the archive removed.
    merged = retained + [controls[slot] for slot in slots if slot in controls]
    merged.extend(row for row in accuracy if (row["domain"], row["currents"], row["method"]) not in replaced)
    payload["corrected_noisy"]["all_accuracy_csv"] = csv_text(merged)


def filter_table(source, keep, fields=None):
    """Filter an embedded CSV while retaining its original columns and header convention."""
    reader = csv.DictReader(io.StringIO(source), fieldnames=fields)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=reader.fieldnames)
    if fields is None:
        writer.writeheader()
    writer.writerows(r for r in reader if keep(r))
    return buffer.getvalue()


def sanitize_publication(payload, replacements):
    """Publish clean archive records and the independently verified corrected-noise runs."""
    revision = payload["corrected_noisy"]["revision"]
    runs = payload["runs"]
    payload["runs"] = {k: r for k, r in runs.items()
                       if r["domain"] == "clean" or r["meta"].get("dataset_revision") == revision}
    payload["seeds"] = {k: v for k, v in payload["seeds"].items() if k in payload["runs"]}
    payload["residuals"] = {k: v for k, v in payload.get("residuals", {}).items() if k.startswith("clean__")}
    for name in ("conditions", "physics"):
        payload["derivatives"][name] = [r for r in payload["derivatives"][name] if r["domain"] == "clean"]
    equal = payload["equal_budget"]
    equal["rows"] = [r for r in equal["rows"] if r["domain"] == "clean"]
    # The equal-budget export also contains the four corrected 20 × 13 supervised baselines.
    equal["csv"] = filter_table(equal["csv"], lambda r: r["domain"] == "clean" or
                                (r["method"] in ("fno", "mlp") and
                                 f"{r['domain']}__{r['currents']}__{r['method']}" in payload["runs"]))
    fields = next(csv.reader(io.StringIO(equal["csv"])))
    slots = set(archived_pinn_slots())
    for name in ("fine_cv", "fine_cv_width", "fine_cv_budget", "fine_cv_300", "fine_cv_w001"):
        study = payload.get(name)
        if not study:
            continue
        large = name in ("fine_cv_300", "fine_cv_w001")
        covered = {s for s in slots if (s[1] == "correction_w001") == (name == "fine_cv_w001")}
        if large and covered <= replacements.keys():
            del payload[name]
            continue

        def keep(row):
            return row["domain"] == "clean" and (not large or
                    (int(row["currents"]), row["method"], row["start"]) not in replacements)

        study["rows"] = [r for r in study["rows"] if keep(r)]
        if "reference" in study:
            study["reference"] = [r for r in study["reference"] if r["domain"] == "clean"]
        if "cases" in study:
            study["cases"] = {k: v for k, v in study["cases"].items() if k.startswith("clean__")}
        for table in ("summary_csv", "case_csv"):
            study[table] = filter_table(study[table], keep)
        matched = {(count, ARCHIVED_PINN + method + "_" + start) for count, method, start in replacements}
        study["accuracy_csv_append"] = filter_table(study["accuracy_csv_append"],
            lambda r: r["domain"] == "clean" and (int(r["currents"]), r["method"]) not in matched, fields)
        if name == "fine_cv_300":
            # The original audit and timing aggregates pool clean and superseded noisy runs.
            study.pop("native_audit", None)
            study.pop("graph_timing", None)
    for k in ("selected_native_noise_rms", "index_s", "total_prepare_s"):
        payload["preparation"].pop(k, None)
    payload["cnn_prep"].pop("gaussian_noisy", None)
    # These preparation timings and counts combine the two original domains. The
    # corrected grid-native preparation records live in corrected_noisy.preparation.
    payload["grid_comparison"].pop("preparation", None)


def csv_text(rows):
    if not rows:
        return ""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def reference_stem(root, domain, count, arch, seed):
    folder = root / ("grid290_results" if domain == "clean" else "corrected_noisy_results/grid290")
    return folder / f"seed{seed}" / f"{domain}__{count}__{arch}"


def read_pair(stem):
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as z:
        data = dict(z)
    return data, json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))


def collect(root):
    conditions = []
    for condition, folder in (("TTT", "ttt_290_results"), ("Derivative inputs", "derivative_input_290_results"),
                              ("PINN", "pinn290_refinement_results")):
        pattern = "seed*/*__*__*.json" if condition == "Derivative inputs" else "*__*__*.json"
        for path in sorted((root / folder).glob(pattern)):
            stem = path.with_suffix("")
            if not stem.with_suffix(".npz").is_file():
                continue
            parts = path.stem.split("__")
            domain, current_text, method = parts[:3]
            if domain not in ("clean", "gaussian_noisy") or current_text not in ("1", "3"):
                continue
            count = int(current_text)
            seed = int(path.parent.name[4:]) if condition == "Derivative inputs" else 0
            if condition == "PINN":
                if len(parts) != 5 or method not in PINN_METHODS:
                    continue
                start, anchor_text = parts[3:]
                anchor = int(anchor_text.split("_",1)[0].removeprefix("anchor"))
                name = PINN_METHODS[method]
                architecture = ""
            else:
                architecture = method.removesuffix("_ttt")
                if architecture not in FAMILIES:
                    continue
                name = FAMILIES[architecture] + (" + TTT" if condition == "TTT" else " with derivative inputs")
                start, anchor = "", 0
            data, meta = read_pair(stem)
            row = dict(domain=domain, currents=count, experiment=condition, method=method, label=name, seed=seed,
                       start=start, anchor=anchor, architecture=architecture, n_test=len(data["ids"]),
                       result=stem.relative_to(root).as_posix())
            conditions.append((row, data, meta))
    return conditions


def initializer(root, row, ids):
    start, domain, count = row["start"], row["domain"], row["currents"]
    if start == "center":
        return np.full((len(ids),8),.5), 0., 0., 0.
    suffix = f"{domain}__{count}__fno"
    if start == "fno_ttt":
        stem = root / "ttt_290_results" / (suffix + "_ttt")
    elif start == "fno_derivatives":
        stem = root / "derivative_input_290_results/seed0" / suffix
    else:
        stem = reference_stem(root, domain, count, "fno", 0)
    source,info=read_pair(stem)
    np.testing.assert_array_equal(source["ids"][:len(ids)],ids)
    theta=np.clip(source["theta"][:len(ids)].astype(np.float64),1.e-5,1.-1.e-5)
    return theta, info["test_s"] / info["n_test"], info["train_s"], info.get("tune_s", 0.)


def describe(row, data, meta, root, ids, truth, errors, study_bounds):
    n = 300 if row["experiment"] == "PINN" else 389
    revision = "original_clean" if row["domain"] == "clean" else "corrected_grid_native_v1"
    expected = dict(domain=row["domain"], currents=row["currents"], dataset_revision=revision,
                    source_grid=[290, 151], n_test=n)
    if row["experiment"] == "PINN":
        stages = {"joint": 500} if row["method"] == "standard" else {"field_prefit": 236, "joint": 139, "correction": 125}
        expected.update(start=row["start"], method=row["method"], total_updates=500,
                        stages=stages, anchor_weight=row["anchor"])
    for field, value in expected.items():
        if meta.get(field) != value:
            raise ValueError(f"{row['result']}: expected {field}={value!r}, found {meta.get(field)!r}")
    pinn_updates = 500 if row["experiment"] == "PINN" else 0
    ttt_updates = 150 if row["experiment"] == "TTT" or row["start"] == "fno_ttt" else 0
    learned_start = row["experiment"] == "TTT" or row["start"] in ("fno", "fno_ttt", "fno_derivatives")
    row.update(dataset_revision=revision, observation_grid="290x151",
               initialization_grid="290x151" if learned_start else "",
               pinn_updates=pinn_updates, ttt_updates=ttt_updates,
               per_material_updates=pinn_updates + ttt_updates)
    np.testing.assert_array_equal(data["ids"], ids[:n])
    lo, hi, theta = (data[k] for k in ("lo", "hi", "theta"))
    if theta.shape != (n, 8) or not np.isfinite(theta).all() or np.any((theta < 0) | (theta > 1)):
        raise ValueError("Invalid coefficient predictions in " + row["result"])
    ref, ref_meta = read_pair(reference_stem(root, row["domain"], row["currents"], row["architecture"] or "fno", row["seed"]))
    np.testing.assert_array_equal(ref["ids"][:n], ids[:n])
    for bounds, key in ((lo, "lo"), (hi, "hi")):
        np.testing.assert_allclose(bounds, ref[key][:n], atol=2e-7, rtol=0)
    study_bounds.setdefault((row["domain"], row["currents"]), np.stack((ref["lo"], ref["hi"])))
    theta0 = data["theta0"] if row["experiment"] == "PINN" else ref["theta"][:n]
    if row["experiment"] == "TTT":
        np.testing.assert_allclose(theta0, data["theta0"], atol=5e-5, rtol=0)
    d, t = errors(theta, truth[:n], lo, hi)
    d0, t0 = errors(theta0, truth[:n], lo, hi)
    if row["experiment"] == "PINN":
        np.testing.assert_array_equal(data["total_updates"], np.full(n, 500))
        expected, init, training, tuning = initializer(root,row,ids[:n])
        np.testing.assert_array_equal(theta0,expected)
        if row["anchor"]:
            reference,*_=initializer(root,dict(row,start=meta["anchor_reference"]),ids[:n])
            np.testing.assert_array_equal(data["anchor_theta"],reference)
        np.testing.assert_array_equal(data["theta_true"],truth[:n])
        fit = float(np.mean(data["elapsed_s"]))
    elif row["experiment"] == "TTT":
        if meta["ttt_steps"] != 150:
            raise ValueError("Unexpected TTT schedule")
        # Measured adaptation already makes the forward passes needed to return its prediction.
        init, training, tuning, fit = 0., meta["train_s"], meta["tune_s"], meta["test_s"]/n
    else:
        if meta["epochs"] != 100:
            raise ValueError("Unexpected supervised schedule")
        init, training, tuning, fit = 0., meta["train_s"], 0., meta["test_s"]/n
    row.update(pipeline_s_per_material=init+fit, fit_s_per_material=fit, initialization_s_per_material=init,
               shared_training_s=training, validation_search_s=tuning, parameters=meta.get("parameters",meta.get("trainable_parameters")),
               selected_lr=meta.get("ttt_lr"), best_epoch=meta.get("best_epoch"), baseline_parameters=ref_meta["parameters"],
               anchor_reference=meta.get("anchor_reference") if row["anchor"] else None,
               reference_policy=meta.get("reference_policy","start") if row["anchor"] else "start",
               validation_scores=meta.get("validation_score_by_rate"), reused_control=bool(meta.get("reused_clean_result")),
               device=meta.get("device", meta.get("gpu","GPU")))
    if row["experiment"] == "TTT":
        row["residual_before"] = float(np.median(data["residual_before"]))
        row["residual_after"] = float(np.median(data["residual_after"]))
    if row["experiment"] == "PINN":
        row["D_drift_pct"] = 100*float(np.median(data["anchor_d_relative_l2"]))
        row["t_drift_pct"] = 100*float(np.median(data["anchor_t_relative_l2"]))
        row["median_c_rmse"] = float(np.median(data["c_rmse"]))
        row["median_v_rmse"] = float(np.median(data["v_rmse"]))
    if row["experiment"] == "Derivative inputs" and "baseline_test_s_same_protocol" in meta:
        row["baseline_inference_s_matched"]=meta["baseline_test_s_same_protocol"]/n
    metrics=dict(d=d,t=t,d0=d0,t0=t0,span=np.minimum(hi,2)-np.maximum(lo,0))
    if row["experiment"]=="TTT":
        metrics.update(res0=data["residual_before"],res=data["residual_after"])
    return metrics


def summarize(metrics, selection):
    d,t,d0,t0,span=(metrics[k][selection] for k in ("d","t","d0","t0","span"))
    stats=dict(n=len(d), D=float(np.median(d)), t=float(np.median(t)),
                baseline_D=float(np.median(d0)), baseline_t=float(np.median(t0)),
                paired_D_change=float(np.median(d-d0)), paired_t_change=float(np.median(t-t0)),
                D_improved=int(np.sum(d<d0)), t_improved=int(np.sum(t<t0)), observed_span=float(np.median(span)))
    if "res" in metrics:
        before,after=metrics["res0"][selection],metrics["res"][selection]
        stats.update(residual_before=float(np.median(before)),residual_after=float(np.median(after)),
                     residual_improved=int(np.sum(after<before)))
    return stats


def build(root, payload, errors):
    conditions = collect(root)
    # A checkout with only some of the published archives must not silently erase
    # conditions from a prior verified report. Partial studies can still grow.
    published = {r["result"] for r in payload.get("transport290", {}).get("rows", ())
                 if r.get("observation_grid") == "290x151"}
    available = {r["result"] for r, _, _ in conditions}
    if missing := published - available:
        raise ValueError("Missing previously published 290-grid result: " + min(missing))
    if not conditions:
        sanitize_publication(payload, {})
        return
    validation_file=root/"ttt_290_results/validation_sweep.csv"
    unadapted={}
    if validation_file.is_file():
        with validation_file.open(encoding="utf-8",newline="") as table:
            for r in csv.DictReader(table):
                if int(r["steps"])==0:
                    unadapted[r["domain"],int(r["currents"]),r["architecture"]]=float(r["median_logD_mse"])
    with np.load(root/"corrected_noisy_results/material_index.npz") as index:
        mask = index["split"]=="test"
        ids, truth = index["ids"][mask], index["theta"][mask]
    rows, summary_rows, accuracy, material_rows = [], [], [], []
    replacements = {}
    study_bounds, groups = {}, {}
    for row, data, meta in conditions:
        metrics = describe(row,data,meta,root,ids,truth,errors,study_bounds)
        if row["experiment"]=="TTT":
            row["validation_unadapted"]=unadapted.get((row["domain"],row["currents"],row["architecture"]))
            row["residual_improved"]=int(np.sum(data["residual_after"]<data["residual_before"]))
        groups[row["domain"],row["currents"],row["experiment"],row["method"],row["start"],row["anchor"],row["seed"],row["reference_policy"]] = metrics
        row["subsets"] = {}
        for cohort in ("all","300","30","8","6","1"):
            size = row["n_test"] if cohort=="all" else int(cohort)
            select = np.isin(ids[:row["n_test"]],payload["equal_budget"]["shared_ids"]) if cohort=="6" else slice(0,size)
            row["subsets"][cohort]=summarize(metrics, select)
        rows.append(row)
        for i,mid in enumerate(data["ids"]):
            detail = dict(domain=row["domain"], currents=row["currents"], experiment=row["experiment"],
                          method=row["method"], start=row["start"], anchor=row["anchor"], anchor_reference=row["anchor_reference"], seed=row["seed"],
                          material_id=int(mid), observed_lo=data["lo"][i], observed_hi=data["hi"][i],
                          D_pct=metrics["d"][i], t_rmse=metrics["t"][i], baseline_D_pct=metrics["d0"][i],
                          baseline_t_rmse=metrics["t0"][i])
            for k in ("elapsed_s","c_rmse","v_rmse","residual_before","residual_after","anchor_d_relative_l2","anchor_t_relative_l2"):
                if k in data and np.ndim(data[k])==1:
                    detail[k]=data[k][i]
            material_rows.append(detail)
    for row in rows:
        key=(row["domain"],row["currents"],row["experiment"],row["method"],row["start"],row["anchor"],row["seed"],row["reference_policy"])
        met=groups[key]
        clean=groups.get(("clean",*key[1:]))
        one=groups.get((key[0],1,*key[2:]))
        if row["currents"]==3 and one is not None:
            for cohort,stats in row["subsets"].items():
                select=(np.isin(ids[:row["n_test"]],payload["equal_budget"]["shared_ids"])
                        if cohort=="6" else slice(0,stats["n"]))
                for prop,field in [("D","d"),("t","t"),("observed_span","span")]:
                    stats["three_minus_one_"+prop]=float(np.median((met[field]-one[field])[select]))
            for prop in ("D","t","observed_span"):
                row["three_minus_one_"+prop]=row["subsets"]["all"]["three_minus_one_"+prop]
        if row["domain"]=="gaussian_noisy" and clean is not None:
            for cohort,stats in row["subsets"].items():
                select=(np.isin(ids[:row["n_test"]],payload["equal_budget"]["shared_ids"])
                        if cohort=="6" else slice(0,stats["n"]))
                stats["noisy_minus_clean_D"]=float(np.median((met["d"]-clean["d"])[select]))
                stats["noisy_minus_clean_t"]=float(np.median((met["t"]-clean["t"])[select]))
        if row["experiment"]=="PINN":
            for contrast,start,anchor in (("unanchored",row["start"],0), ("center","center",row["anchor"]), ("standard_FNO_start","fno",row["anchor"])):
                reference=groups.get((*key[:4],start,anchor,row["seed"],row["reference_policy"] if anchor else "start"))
                if reference is not None:
                    row[contrast+"_D_change"]=float(np.median(met["d"]-reference["d"]))
                    row[contrast+"_t_change"]=float(np.median(met["t"]-reference["t"]))
        info={k:v for k,v in row.items() if k not in ("subsets","validation_scores")}
        summary_rows.append({**info,**row["subsets"]["all"]})
        if row["seed"]!=0:
            continue
        full,shared=row["subsets"]["all"],row["subsets"]["6"]
        slug=PREFIX+"_".join(str(i) for i in (row["experiment"].replace(" ","_").lower(),row["method"],row["start"],row["anchor"]) if i!="")
        if row["anchor"] and row["reference_policy"]!="start":
            slug += "_ref_"+row["reference_policy"]
        acc=dict(domain=row["domain"],currents=row["currents"],method=slug,
                 family="PINN refinement" if row["experiment"]=="PINN" else "Supervised and TTT",
                 arm=" / ".join(x for x in (row["label"],STARTS.get(row["start"],""),"anchored" if row["anchor"] else "") if x),
                 n_test=row["n_test"], D_median_pct=full["D"],t_median_rmse=full["t"],median_observed_c_span=full["observed_span"],
                 matched6_D_median_pct=shared["D"],matched6_t_median_rmse=shared["t"],matched6_median_observed_c_span=shared["observed_span"],
                 ttt_updates=row["ttt_updates"], pinn_updates=row["pinn_updates"],
                 per_material_updates=row["per_material_updates"],
                 budget=500 if row["experiment"]=="PINN" else (150 if row["experiment"]=="TTT" else "100 epochs"),
                 device=row["device"],dataset_revision=row["dataset_revision"],
                 observation_grid=row["observation_grid"], initialization_grid=row["initialization_grid"])
        for k in ("pipeline_s_per_material","fit_s_per_material","initialization_s_per_material","shared_training_s","validation_search_s"):
            acc[k]=row[k]
        if row["experiment"]=="PINN":
            acc.update(field_prefit_updates=0 if row["method"]=="standard" else 236,
                       joint_updates=500 if row["method"]=="standard" else 139,
                       correction_updates=0 if row["method"]=="standard" else 125)
            if row["domain"] == "clean" and row["anchor"] == 0 and row["start"] in ("center", "fno_ttt"):
                slot = (row["currents"], row["method"], row["start"])
                if slot in replacements:
                    raise ValueError(f"Duplicate native PINN replacement for {slot!r}")
                replacements[slot] = acc
        accuracy.append(acc)
    merge_accuracy(payload, accuracy, replacements)
    sanitize_publication(payload, replacements)
    packed = gzip.compress(csv_text(material_rows).encode("utf-8"), mtime=0)
    payload["transport290"]=dict(rows=rows, summary_csv=csv_text(summary_rows), materials_gz=base64.b64encode(packed).decode("ascii"))


def exports(study):
    material_text=gzip.decompress(base64.b64decode(study["materials_gz"])).decode("utf-8")
    return {"transport290_accuracy_cost.csv":study["summary_csv"],"transport290_materials.csv":material_text}


def inject(root,html):
    tab_ids="overview|noise-retests|ttt-290|inverse-derivatives|transport-290|pinn-workflows|cross-domain-290|jax-290"
    html=re.sub(r'<button data-tab="(?:'+tab_ids+r')">[^<]*</button>','',html)
    key='<button data-tab="accuracy">Accuracy</button>'
    experiments=('<button data-tab="noise-retests">Noise retest status</button>'
                 '<button data-tab="ttt-290">Test-time training</button>'
                 '<button data-tab="inverse-derivatives">Derivative inputs</button>'
                 '<button data-tab="transport-290">PINN refinement</button>'
                 '<button data-tab="cross-domain-290">Clean ↔ noise transfer</button>'
                 '<button data-tab="jax-290">JAX differentiable solver</button>'
                 '<button data-tab="pinn-workflows">PINN workflows</button>')
    if html.count(key)!=1:
        raise ValueError("Expected exactly one master Accuracy view")
    html=html.replace(key,'<button data-tab="overview">Overview</button>'+key+experiments,1)
    return html.replace('return views.has(view)?view:"accuracy";','return views.has(view)?view:"overview";')
