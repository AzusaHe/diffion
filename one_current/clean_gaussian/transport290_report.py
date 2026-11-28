"""Score 290-grid test-time adaptation, derivative inputs and PINN refinements."""
import base64
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np


PINN_METHODS = {"standard": "Standard PINN", "correction_w001": "Data-first + correction (w = 0.01)",
                "correction_w1": "Data-first + correction (w = 1)", "correction_w100": "Data-first + correction (w = 100)"}
STARTS = {"center": "Center", "fno": "FNO", "fno_ttt": "FNO + TTT", "fno_derivatives": "Derivative-input FNO"}
FAMILIES = {"fno": "FNO", "conv_mlp": "CNN-MLP"}
PREFIX = "transport290_"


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
    return dict(d=d,t=t,d0=d0,t0=t0,span=np.minimum(hi,2)-np.maximum(lo,0))


def summarize(metrics, selection):
    d,t,d0,t0,span=(metrics[k][selection] for k in ("d","t","d0","t0","span"))
    return dict(n=len(d), D=float(np.median(d)), t=float(np.median(t)),
                baseline_D=float(np.median(d0)), baseline_t=float(np.median(t0)),
                paired_D_change=float(np.median(d-d0)), paired_t_change=float(np.median(t-t0)),
                D_improved=int(np.sum(d<d0)), t_improved=int(np.sum(t<t0)), observed_span=float(np.median(span)))


def build(root, payload, errors):
    conditions = collect(root)
    if not conditions:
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
            row["three_minus_one_D"]=float(np.median(met["d"]-one["d"]))
            row["three_minus_one_t"]=float(np.median(met["t"]-one["t"]))
            row["three_minus_one_observed_span"]=float(np.median(met["span"]-one["span"]))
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
                 ttt_updates=150 if row["experiment"]=="TTT" or row["start"]=="fno_ttt" else 0,
                 budget=500 if row["experiment"]=="PINN" else (150 if row["experiment"]=="TTT" else "100 epochs"),
                 device=row["device"],dataset_revision="corrected_grid_native_v1" if row["domain"]=="gaussian_noisy" else "original_clean",
                 initialization_grid="290x151" if row["start"] and row["start"]!="center" else "")
        for k in ("pipeline_s_per_material","fit_s_per_material","initialization_s_per_material","shared_training_s","validation_search_s"):
            acc[k]=row[k]
        if row["experiment"]=="PINN":
            acc.update(field_prefit_updates=0 if row["method"]=="standard" else 236,
                       joint_updates=500 if row["method"]=="standard" else 139,
                       correction_updates=0 if row["method"]=="standard" else 125)
        accuracy.append(acc)
    previous=csv.DictReader(io.StringIO(payload["corrected_noisy"]["all_accuracy_csv"]))
    retained=[r for r in previous if not r["method"].startswith(PREFIX)]
    payload["corrected_noisy"]["all_accuracy_csv"]=csv_text(retained+accuracy)
    packed = gzip.compress(csv_text(material_rows).encode("utf-8"), mtime=0)
    payload["transport290"]=dict(rows=rows, summary_csv=csv_text(summary_rows), materials_gz=base64.b64encode(packed).decode("ascii"))


def exports(study):
    material_text=gzip.decompress(base64.b64decode(study["materials_gz"])).decode("utf-8")
    return {"transport290_accuracy_cost.csv":study["summary_csv"],"transport290_materials.csv":material_text}


def inject(root,html):
    tag='<button data-tab="transport-290">290-grid PINN and inverse models</button>'
    if tag not in html:
        html=html.replace('<button data-tab="accuracy">Accuracy</button>','<button data-tab="accuracy">Accuracy</button>'+tag,1)
    return html
