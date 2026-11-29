"""Score grid-native reruns in the published slots for the earlier downsampled PINNs."""
import csv
import hashlib
import io
import json

import numpy as np

if __package__:
    from . import corrected_pilot290_report
    from .derivative_report import build_comparison
    from .equal_budget_report import STAGES, summary
    from .transport290_report import csv_text
else:
    import corrected_pilot290_report
    from derivative_report import build_comparison
    from equal_budget_report import STAGES, summary
    from transport290_report import csv_text


DOMAIN = "gaussian_noisy"
REVISION = "corrected_grid_native_v1"
FOLDER = "corrected_binned_pinn_results"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(text):
    return list(csv.DictReader(io.StringIO(text)))


def mark_clean_grid(row):
    slug=row["method"]
    if row["domain"]=="clean" and slug.startswith("pinn_"):
        row["observation_grid"]="40x104" if slug.startswith("pinn_fine_") else "20x13"
        row["initialization_grid"]="20x13" if slug.endswith("_fno_ttt") else ""
        row["dataset_revision"]="original_clean"
    return row


def grid_for(slug):
    return (40, 26) if slug.startswith("pinn_fine_") else (20, 13)


def cohort(payload, count, width):
    # Materials 37 and 45 have only the initial frame in the one-current 20-bin
    # upload. All eight have a positive time span at three currents and at 40 bins.
    n = 6 if count == 1 and width == 20 else 8
    return [m["id"] for m in payload["materials"][:n]]


def verify_source(meta, prep):
    assert meta["dataset_revision"] == REVISION
    assert meta["source_grid"] == prep["source_grid"]
    assert meta["input_sha256"] == prep["input_sha256"]
    assert meta["source_folder"] == prep["source_folder"]
    if "source_sha256" in meta:
        assert meta["source_sha256"] == prep["source_sha256"]


def warm_starts(directory, payload, errors):
    warm = {}
    prep = payload["corrected_noisy"]["preparation"]["20"]
    for count in (1, 3):
        stem = directory / "starts" / f"{DOMAIN}__{count}__fno_ttt"
        if not stem.with_suffix(".json").is_file():
            continue
        md = read_json(stem.with_suffix(".json"))
        verify_source(md, prep)
        archive = stem.with_suffix(".npz")
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == md["predictions_sha256"]
        with np.load(archive, allow_pickle=False) as source:
            ids, theta, lo, hi, elapsed = (source[k] for k in ("ids", "theta", "lo", "hi", "init_s"))
            baseline = payload["runs"][f"{DOMAIN}__{count}__fno"]
            obs = np.asarray(baseline["observations"][:8])
            np.testing.assert_array_equal(ids, obs[:, 0])
            np.testing.assert_allclose(source["theta0"], obs[:, 5:], atol=1e-6, rtol=0)
            np.testing.assert_allclose(np.column_stack([lo,hi]), obs[:, 3:5], atol=2e-7, rtol=0)
            np.testing.assert_array_equal(source["ttt_updates"], 150*np.isin(ids, cohort(payload,count,20)))
            np.testing.assert_allclose(elapsed.sum(), md["test_s"])
            np.testing.assert_allclose(md["train_s"],baseline["training"])
            assert md["ttt_steps"] == 150 and np.all(elapsed > 0) and np.all((theta >= 0) & (theta <= 1))
            assert md["weight_sha256"] == baseline["meta"]["checkpoint_sha256"]
            d,t = errors(theta, [m["truth"] for m in payload["materials"][:8]],lo,hi)
            warm[count] = dict(observations=np.column_stack((ids,d,t,lo,hi,theta)).tolist(),
                               timing_by_id=dict(zip(ids.tolist(), elapsed.tolist())), per_s=md["per_s"],
                               training=md["train_s"], tuning=md["tune_s"], predictions_sha256=md["predictions_sha256"],
                               seedfield_sha256=md["seedfield_sha256"])
    return warm


def validate_prediction(root, payload, path, count, slug):
    width, _ = grid_for(slug)
    clean_label = payload["names"].get(slug)
    if not clean_label:
        clean_label = next(r["name"] for r in payload["equal_budget"]["rows"] if r["slug"] == slug)
    md = read_json(path)
    prep = payload["corrected_noisy"]["preparation"][str(width)]
    verify_source(md, prep)
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as source:
        data = dict(source)
    ids = cohort(payload, count, width)
    np.testing.assert_array_equal(data["ids"], ids)
    selected = [m["chosen"][:count] for m in payload["materials"] if m["id"] in ids]
    np.testing.assert_array_equal(md["current_indices"], selected)
    if "current_indices" in data:
        np.testing.assert_array_equal(data["current_indices"], selected)
    ref = payload["runs"][f"{DOMAIN}__{count}__" + ("fno" if width == 20 else "fno_grid40")]
    bounds = np.asarray([r for r in ref["observations"] if r[0] in ids])
    np.testing.assert_array_equal(bounds[:, 0], ids)
    for i, k in ((3, "lo"), (4, "hi")):
        np.testing.assert_allclose(data[k], bounds[:, i], atol=2e-7, rtol=0)
    theta = data["theta"]
    assert theta.shape == (len(ids), 8) and np.all((theta >= 0) & (theta <= 1)), path
    assert np.isfinite(md["test_s"]) and md["test_s"] > 0, path
    return md, data, clean_label


def condition(root, payload, path, count, slug, warm, errors):
    md, data, label = validate_prediction(root, payload, path, count, slug)
    ids = data["ids"].tolist()
    truth = [m["truth"] for m in payload["materials"] if m["id"] in ids]
    d, t = errors(data["theta"], truth, data["lo"], data["hi"])
    observations = [[mid, de, te, l, h, *theta] for mid, de, te, l, h, theta in
                    zip(ids, d.tolist(), t.tolist(), data["lo"].tolist(), data["hi"].tolist(), data["theta"].tolist())]
    source = warm.get(count) if slug.endswith("_fno_ttt") else None
    if slug.endswith("_fno_ttt") and source is None:
        raise ValueError(f"Missing corrected FNO + TTT initialization for {path.name}")
    if md.get("start_sha256"):
        assert md["start_sha256"] == source["predictions_sha256"], path
    if md.get("seedfield_sha256"):
        assert md["seedfield_sha256"] == source["seedfield_sha256"], path
    init = float(np.mean([source["timing_by_id"][mid] for mid in ids])) if source else 0.
    if "theta0" in data:
        prior = {r[0]: r[5:] for r in source["observations"]} if source else {}
        expected = [np.clip(prior[mid], 1e-5, 1-1e-5) if source else np.full(8, .5) for mid in ids]
        np.testing.assert_allclose(data["theta0"], expected, atol=1e-6, rtol=0)
    width, frames = grid_for(slug)
    stage = md["test_s"] / len(ids)
    item = dict(name=label, slug=slug, domain=DOMAIN, count=count, n=len(ids), observations=observations,
                family="PINN refinement", dataset_revision=REVISION, observation_grid=f"{width}x{frames}",
                initialization_grid="20x13" if source else "", source_folder=md["source_folder"],
                input_sha256=md["input_sha256"], result_path=path.with_suffix("").relative_to(root).as_posix(),
                init_s=init, stage_s=stage, per_s=init+stage, training=source["training"] if source else 0.,
                tuning=source["tuning"] if source else 0., meta=md, individual_times=None)
    return item, data


def append_equal(root, payload, paths, warm, errors):
    clean = {(r["slug"], r["count"], r["arm"]): r for r in payload["equal_budget"]["rows"] if r["domain"] == "clean"}
    rows, summaries, details = [], [], []
    for (count, slug, arm), path in paths.items():
        row, data = condition(root, payload, path, count, slug, warm, errors)
        md, ids = row.pop("meta"), data["ids"].tolist()
        reference = clean[slug, count, arm]["stages"]
        assert md["stages"] == reference and md["budget"] == sum(reference.values()) == 1000
        assert md["arm"] == arm and md["spatial_derivative_weight"] == float(arm == "slopes")
        assert md["lbfgs_steps"] == 0
        np.testing.assert_array_equal(data["total_updates"], np.full(len(ids), 1000))
        np.testing.assert_array_equal(data["pinn_updates"] + data["ttt_updates"], data["total_updates"])
        stages = md.get("stages_by_material", [reference] * len(ids))
        if isinstance(stages, dict):
            stages = [stages[str(mid)] for mid in ids]
        for index, allocation in enumerate(stages):
            assert set(allocation) <= set(STAGES) and all(isinstance(v, int) and v >= 0 for v in allocation.values())
            assert allocation.get("ttt", 0) == data["ttt_updates"][index] and sum(allocation.values()) == 1000
            known = slug if allocation.get("ttt") else slug.replace("_fno_ttt", "_center")
            assert allocation == clean[known, count, arm]["stages"]
        row.update(stages=reference, stages_by_material=stages, budget=1000, arm=arm, gates=[],
                   ineligible=[{"id": m["id"]} for m in payload["materials"][:8] if m["id"] not in ids],
                   device=md.get("gpu") or md["device"], forward_s=md.get("forward_s", 0.)/len(ids))
        score = summary(row, np.asarray(row["observations"]), reference, [], payload["equal_budget"]["shared_ids"])
        for key in ("dataset_revision", "observation_grid", "initialization_grid", "input_sha256", "result_path"):
            score[key] = row[key]
        varying = [s for s in STAGES if len({a.get(s, 0) for a in stages}) > 1]
        score.update(per_material_updates=1000, pinn_updates="" if "ttt" in varying else 1000-reference.get("ttt", 0),
                     eligible_material_ids=" ".join(map(str, ids)), intended_n_test=8)
        if varying:
            # A blank numeric column means that the count varies. The compact JSON
            # and the material-level CSV give the exact allocation for every fit.
            for stage in varying:
                score[stage + "_updates"] = ""
            score["stages_by_material"] = json.dumps(dict(zip(ids, stages)), separators=(",", ":"))
        for obs, allocation in zip(row["observations"], stages):
            details.append(dict(domain=DOMAIN, currents=count, method=slug, arm=arm, material_id=obs[0],
                                observation_grid=row["observation_grid"], initialization_grid=row["initialization_grid"],
                                observed_c_min=obs[3], observed_c_max=obs[4], scored_c_min=max(0,obs[3]),
                                scored_c_max=min(2,obs[4]), D_pct=obs[1], t_rmse=obs[2],
                                **{s+"_updates":allocation.get(s,0) for s in STAGES},
                                total_updates=sum(allocation.values()), dataset_revision=REVISION,
                                result_path=row["result_path"]))
        summaries.append(score)
        rows.append(row)
    payload["equal_budget"]["rows"].extend(rows)
    if summaries:
        eq = payload["equal_budget"]
        eq["csv"] = csv_text([mark_clean_grid(r) for r in records(eq["csv"])] + summaries)
        revision = payload["corrected_noisy"]
        revision["all_accuracy_csv"] = csv_text([mark_clean_grid(r) for r in records(revision["all_accuracy_csv"])] + summaries)
    return details


def apply_binned(root, payload, errors):
    directory = root / FOLDER
    prior = payload.get("corrected_binned_pinn", {})
    groups = {}
    for key in ("results", "derivative_results", "derivative_controls", "equal_budget_results"):
        files = {}
        for path in sorted((directory/key).glob(f"{DOMAIN}__*__pinn_*.json")):
            if path.with_suffix(".npz").is_file():
                _,count,slug,*arm = path.stem.split("__")
                files[(int(count), slug, *arm)] = path
        groups[key] = files
    sources = sorted(path.relative_to(directory).as_posix() for files in groups.values() for path in files.values())
    if not set(prior.get("sources", [])) <= set(sources):
        raise ValueError("Previously published corrected downsampled PINN archives are missing.")
    if not sources:
        return
    warm = warm_starts(directory, payload, errors)
    bank = {f"{DOMAIN}__{count}__fno_ttt": run for count,run in warm.items()}
    pilots = []
    for (count, slug), path in groups["results"].items():
        item, _ = condition(root, payload, path, count, slug, warm, errors)
        bank[path.stem] = item
        payload["runs"][path.stem] = item
        score=summary(item,np.asarray(item["observations"]),{},[],payload["equal_budget"]["shared_ids"])
        for k in ("observation_grid","initialization_grid","result_path","input_sha256","dataset_revision"):
            score[k]=item[k]
        pilots.append(score)
    material_rows = append_equal(root,payload,groups["equal_budget_results"],warm,errors)
    matched = groups["derivative_results"].keys() & groups["derivative_controls"].keys()
    cohort_ids = {}
    for count,slug in matched:
        for role in ("derivative_controls", "derivative_results"):
            path = groups[role][count,slug]
            fitted, data, _ = validate_prediction(root, payload, path, count, slug)
            clean = read_json(root/role/path.name.replace(DOMAIN,"clean",1))
            assert fitted["schedule"] == clean["schedule"] and fitted["weights"] == clean["weights"], path
            cohort_ids[count,slug] = data["ids"].tolist()
    def name(slug):
        return payload["names"].get(slug) or next(r["name"] for r in payload["equal_budget"]["rows"] if r["slug"]==slug)
    available = build_comparison(directory,payload["materials"],bank,errors,name,preview=True,
                                 domains=(DOMAIN,),cohort_ids=cohort_ids)
    if available:
        for r in available["conditions"]:
            width,frames = grid_for(r["method"])
            r.update(dataset_revision=REVISION, observation_grid=f"{width}x{frames}",
                     initialization_grid="20x13" if r["start"]=="fno_ttt" else "")
        payload["derivatives"]["conditions"].extend(available["conditions"])
    for count in (1,3):
        path = directory/"derivative_results"/f"fixed_field_physics_{count}.json"
        if path.is_file():
            residual = read_json(path)
            verify_source(residual,payload["corrected_noisy"]["preparation"]["20"])
            for weight in (0,1):
                selected = [r for r in residual["rows"] if r["derivative_weight"] == weight]
                assert sorted(r["material_id"] for r in selected) == cohort(payload, count, 20)
            for row in residual["rows"]:
                assert row["domain"] == DOMAIN and row["currents"] == count
                assert all(np.isfinite(row[k]) and row[k]>=0 for k in ("fitted","truth"))
                row["dataset_revision"] = REVISION
                payload["derivatives"]["physics"].append(row)
    residuals=[]
    for row in payload["derivatives"]["physics"]:
        flat={k:v for k,v in row.items() if k not in ("fitted_components","truth_components")}
        flat.update(observation_grid="20x13",dataset_revision=row.get("dataset_revision","original_clean"))
        for side in ("fitted","truth"):
            flat.update({side+"_"+k:v for k,v in row[side+"_components"].items()})
        residuals.append(flat)
    payload["derivatives"]["physics_csv"]=csv_text(residuals)
    studies = corrected_pilot290_report.build(root,payload,errors)
    if not set(prior.get("pilot290_studies", [])) <= studies.keys():
        raise ValueError("A previously published corrected 290-grid pilot group is incomplete.")
    fields = next(csv.reader(io.StringIO(payload["equal_budget"]["csv"])))
    original_fields = fields[:fields.index("ineligible_ids")+1]
    master = records(payload["corrected_noisy"]["all_accuracy_csv"])
    for key, updated in studies.items():
        existing = payload[key]
        existing["rows"].extend(updated["rows"])
        existing["cases"].update(updated["cases"])
        for field in ("case_csv","summary_csv"):
            existing[field] = csv_text(records(existing[field]) + records(updated[field]))
        rows = list(csv.DictReader(io.StringIO(updated["accuracy_csv_append"]),fieldnames=fields))
        original = io.StringIO(newline="")
        writer = csv.DictWriter(original,fieldnames=original_fields,extrasaction="ignore")
        writer.writerows(rows)
        existing["accuracy_csv_append"] += original.getvalue()
        for row in rows:
            warm = row["method"].endswith("_fno_ttt")
            row.update(dataset_revision=REVISION, observation_grid="290x151",
                       initialization_grid="20x13" if warm else "",
                       pinn_updates=500 if key=="fine_cv_budget" else 400,
                       per_material_updates=row["budget"])
            master.append(row)
    if studies:
        payload["corrected_noisy"]["all_accuracy_csv"] = csv_text(master)
    payload["corrected_binned_pinn"] = dict(sources=sources, pilot290_studies=list(studies),
                                           equal=len(groups["equal_budget_results"]),
                                           pilots=len(groups["results"]), derivative_pairs=len(matched),
                                           pilot_csv=csv_text(pilots),material_csv=csv_text(material_rows))
