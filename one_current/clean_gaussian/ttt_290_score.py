"""Score the 290-grid TTT fits on each material's own observed concentration interval."""
import csv
import json

import numpy as np
import torch

from report import HERE, errors
from ttt_290 import ConvMLP, FNO, mmap_grid_field, prepare_chunk, score


OUT = HERE / "ttt_290_results"


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


@torch.inference_mode()
def validation_without_adaptation(domain, k, arch, model_meta):
    leaf = HERE / f"trained_models/grid_290x151/{domain}/{k}_current/seed_0/{arch}"
    archive = HERE / "cache" / ("binned_290x151.npz" if domain=="clean" else "corrected_noisy_supervised/290x151/inputs.npz")
    model = FNO(k) if arch=="fno" else ConvMLP(k,290)
    model.load_state_dict(torch.load(leaf/"best.pt",weights_only=True,map_location="cpu"))
    model.eval()
    scales = torch.tensor(model_meta["input_rms"])
    with np.load(archive,allow_pickle=False) as z:
        common = {s:z[s] for s in ("split","theta","tau","mask","iota")}
    raw=mmap_grid_field(archive,domain)
    rows=np.flatnonzero(common["split"]=="val")[:100]
    predictions,bounds=[],[]
    for i in range(0,len(rows),8):
        x,_,b = prepare_chunk(raw,common,rows[i:i+8],k,scales,"cpu")
        predictions.append(model(x).sigmoid().numpy())
        bounds.append(b)
    data=dict(bounds=np.concatenate(bounds),truth=torch.tensor(common["theta"][rows],dtype=torch.float32))
    return score(np.concatenate(predictions),data,torch.arange(len(rows)))


def main():
    torch.set_num_threads(1)
    with np.load(HERE / "corrected_noisy_results/material_index.npz") as index:
        held = index["split"] == "test"
        ids, truth = index["ids"][held], index["theta"][held]
    summaries, materials, validation = [], [], []
    for domain,arch in (("gaussian_noisy","fno"),("gaussian_noisy","conv_mlp"),("clean","fno")):
        for k in (1,3):
            stem = f"{domain}__{k}__{arch}"
            source = HERE / ("grid290_results" if domain=="clean" else "corrected_noisy_results/grid290") / "seed0"
            meta = json.loads((OUT / f"{stem}_ttt.json").read_text(encoding="utf-8"))
            with np.load(OUT / f"{stem}_ttt.npz") as z, np.load(source / f"{stem}.npz") as baseline:
                np.testing.assert_array_equal(z["ids"],ids)
                np.testing.assert_array_equal(z["theta0"],baseline["theta"])
                for key in ("ids","lo","hi"):
                    np.testing.assert_array_equal(z[key],baseline[key])
                lo, hi = z["lo"], z["hi"]
                db,tb = errors(baseline["theta"],truth,lo,hi)
                da,ta = errors(z["theta"],truth,lo,hi)
                rb,ra = z["residual_before"],z["residual_after"]
            keys = dict(domain=domain, currents=k, architecture=arch, seed=0, grid_x=290, grid_t=151)
            model_meta=json.loads((source/f"{stem}.json").read_text(encoding="utf-8"))
            unadapted=validation_without_adaptation(domain,k,arch,model_meta)
            validation.append(dict(**keys,learning_rate=0,steps=0,eligible_for_rate_selection=False,
                                   selected=False,n_validation=100,median_logD_mse=unadapted))
            for rate,value in meta["validation_score_by_rate"].items():
                validation.append(dict(**keys,learning_rate=float(rate),steps=150,eligible_for_rate_selection=True,
                                       selected=float(rate)==meta["ttt_lr"],n_validation=100,median_logD_mse=value))
            for n in (300,389):
                cohort = slice(n)
                def median(a): return float(np.median(a[cohort]))
                def count(mask): return int(np.sum(mask[cohort]))
                reported = meta["summary"][str(n)]
                np.testing.assert_allclose([median(db),median(da),median(tb),median(ta)],
                    [reported[name] for name in ("D_before","D_after","t_before","t_after")],atol=1e-11)
                summaries.append(dict(**keys,n_test=n,ttt_steps=meta["ttt_steps"],chosen_lr=meta["ttt_lr"],
                    D_before_median_pct=median(db),D_after_median_pct=median(da),D_difference_of_medians_pctpt=median(da)-median(db),
                    D_median_paired_change_pctpt=median(da-db),D_improved_materials=count(da<db),
                    t_before_median_rmse=median(tb),t_after_median_rmse=median(ta),t_difference_of_medians=median(ta)-median(tb),
                    t_median_paired_change=median(ta-tb),t_improved_materials=count(ta<tb),both_improved_materials=count((da<db)&(ta<tb)),
                    residual_before_median=median(rb),residual_after_median=median(ra),residual_improved_materials=count(ra<rb),
                    baseline_inference_s_per_material=meta["base_test_s"]/len(ids),adapt_s_per_material=meta["ttt_s"]/len(ids),
                    test_feature_and_audit_s_per_material=meta["test_preprocessing_s"]/len(ids),
                    validation_adaptation_s=meta["tune_s"],shared_pretraining_s=meta["train_s"]))
            for j,mid in enumerate(ids):
                materials.append(dict(**keys,material_id=int(mid),in_300_pinn_cohort=j<300,measured_lo=float(lo[j]),
                                      measured_hi=float(hi[j]),D_before_pct=db[j],D_after_pct=da[j],D_change_pctpt=da[j]-db[j],
                                      t_before_rmse=tb[j],t_after_rmse=ta[j],t_change=ta[j]-tb[j],
                                      residual_before=float(rb[j]),residual_after=float(ra[j])))
    write_csv(OUT / "accuracy_cost.csv",summaries)
    write_csv(OUT / "paired_materials.csv",materials)
    write_csv(OUT / "validation_sweep.csv",validation)
    print(f"Verified {len(materials)} paired material comparisons across all six conditions.")


if __name__=="__main__":
    main()
