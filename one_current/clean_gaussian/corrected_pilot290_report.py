"""Rescore the corrected historical 290-grid pilots from their paired raw archives."""
import csv
import hashlib
import io
import json

import numpy as np

if __package__:
    from .fine_cv_report import METHODS, STARTS, as_csv, build_fine_cv
    from .fine_cv_width_report import build_width_comparison
    from .fine_cv_budget_report import build_budget_comparison
else:
    from fine_cv_report import METHODS, STARTS, as_csv, build_fine_cv
    from fine_cv_width_report import build_width_comparison
    from fine_cv_budget_report import build_budget_comparison


def build(root, payload, errors):
    source = root / "corrected_binned_pinn_results"
    domain = "gaussian_noisy"
    prep = payload["corrected_noisy"]["preparation"]["290"]
    keys = ("source_grid","source_folder","input_sha256","source_sha256","index_sha256","dataset_revision")
    priors, start_hashes, bounds = {}, {}, {}
    raw = root / "corrected_noisy_results/grid290/seed0"
    for count in (1,3):
        stem = source/"starts"/f"{domain}__{count}__fno_ttt"
        if not stem.with_suffix(".json").is_file():
            return {}
        meta = json.loads(stem.with_suffix(".json").read_text())
        checksum = hashlib.sha256(stem.with_suffix(".npz").read_bytes()).hexdigest()
        assert meta["predictions_sha256"]==checksum and meta["dataset_revision"]==prep["dataset_revision"]
        assert meta["source_grid"]==[20,13] and meta["currents"]==count and meta["seed"]==0
        with np.load(raw/f"{domain}__{count}__fno.npz") as reference, np.load(stem.with_suffix(".npz")) as a:
            np.testing.assert_array_equal(a["ids"],reference["ids"][:8])
            bounds[count] = np.column_stack((reference["lo"][:8],reference["hi"][:8]))
            start_hashes[count] = checksum
            priors[f"{domain}__{count}__fno_ttt"] = dict(training=meta["train_s"], tuning=meta["tune_s"],
                per_s=float(np.mean(a["init_s"])), initialization_seconds=a["init_s"].tolist(),
                ttt_updates_by_id=a["ttt_updates"].tolist(),
                observations=[[int(mid),0.,0.,lo,hi,*theta] for mid,lo,hi,theta in zip(a["ids"],a["lo"],a["hi"],a["theta"])])
    studies = {}
    matched = dict(payload,runs=priors)
    for key,folder,updates in [("fine_cv","fine_cv_results",400),("fine_cv_width","fine_cv_double_results",400),
                               ("fine_cv_budget","fine_cv_double_500_results",500)]:
        files=[(count,start,source/folder/f"{domain}__{count}__{method}_{start}") for count in (1,3)
               for method in METHODS for start in STARTS]
        if not all(stem.with_suffix(ext).is_file() for _,_,stem in files for ext in (".json",".npz")):
            break
        for count,start,stem in files:
            meta = json.loads(stem.with_suffix(".json").read_text())
            if any(meta[k]!=prep[k] for k in keys) or meta["start_sha256"]!=(start_hashes[count] if start=="fno_ttt" else "center"):
                raise ValueError(f"Unmatched corrected source or start at {stem}")
            with np.load(stem.with_suffix(".npz")) as a:
                np.testing.assert_array_equal(np.column_stack((a["lo"],a["hi"])),bounds[count])
                np.testing.assert_array_equal(a["total_updates"],np.full(8,updates))
        result = build_fine_cv(root, payload["materials"], priors, errors, payload["equal_budget"],True,
                               result_dir=source/folder,domains=(domain,))
        if key=="fine_cv_width":
            result=build_width_comparison(root,matched,errors,True,wide=result)
        elif key=="fine_cv_budget":
            result=build_budget_comparison(root,matched,errors,True,longer=result)
        matched[key] = result
        studies[key] = result
    # Add the corrected data and initialization provenance to all dedicated downloads.
    for study in studies.values():
        def stamp(start):
            return dict(dataset_revision=prep["dataset_revision"],observation_grid="290x151",
                        initialization_grid="20x13" if start=="fno_ttt" else "")
        for row in study["rows"]:
            row.update(stamp(row["start"]))
        for group,cases in study["cases"].items():
            for row in cases:
                row.update(stamp("fno_ttt" if group.endswith("_fno_ttt") else "center"))
        for name in ("summary_csv","case_csv"):
            table = list(csv.DictReader(io.StringIO(study[name])))
            study[name] = as_csv([row|stamp(row["start"]) for row in table])
    return studies
