"""CPU replay of the 600 original corrected-noisy 500-step baseline checkpoints.

Use the project's PyTorch environment. This computes field and wall errors
against the paired clean targets and confirms all historical noisy-field scores.
There is no training. All timings come from the original GPU fits.
"""
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import baseline as b

native = b.native
domain = "gaussian_noisy"


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    cohort = native.cohort()
    ids = cohort["ids"][:300]
    assert len(np.unique(ids)) == 300
    results = {}
    meta = {}
    archives = {}
    for k in (1,3):
        fno, _, suffix, meta[k] = native.context(domain, k, "fno", 0, "start")
        assert suffix == "anchor0"
        archive = native.RESULTS / f"{domain}__{k}__standard__fno__{suffix}.npz"
        with np.load(archive) as z:
            a = results[k] = dict(z)
        np.testing.assert_array_equal(a["ids"], ids)
        np.testing.assert_array_equal(a["current_indices"],cohort["chosen"][:300,:k])
        np.testing.assert_array_equal(a["theta_true"],cohort["theta"][:300])
        np.testing.assert_array_equal(a["theta0"],fno[:300])
        assert (a["total_updates"] == 500).all() and (a["elapsed_s"]>0).all()
        archives[k] = dict(path=archive.relative_to(native.HERE).as_posix(),
                           sha256=b.digest(archive),provenance=meta[k])
    rows = []
    max_difference = 0.
    for i, mid in enumerate(ids.tolist()):
        data, (mask,tau,ions), sources = b.load_observations(mid,cohort["chosen"][i],cohort["iota"][i])
        for k in (1,3):
            a = results[k]
            n = int(mask[:k].sum(axis=1).max())
            valid = mask[:k,:n]
            y = data[domain][:k,:n]
            clean = data["clean"][:k,:n]
            lo,hi = float(np.nanmin(y)),float(np.nanmax(y))
            np.testing.assert_array_equal([lo,hi],[a["lo"][i],a["hi"][i]])
            np.testing.assert_array_equal(valid.sum(1),a["valid_frames"][i])
            path = native.checkpoint(domain,k,"fno","anchor0",mid)
            pack = torch.load(path,map_location="cpu",weights_only=True)
            assert pack["provenance"] == dict(meta[k],source_file_sha256=sources[domain])
            assert pack["id"]==mid and pack["total_updates"]==500
            np.testing.assert_array_equal(pack["current_indices"],cohort["chosen"][i,:k])
            np.testing.assert_array_equal(pack["theta0"],a["theta0"][i])
            assert tuple(pack["hidden_widths"])==tuple(native.WIDTHS)
            shot = pack["standard"]["shots"][500]
            native.cv.verify_networks(shot["params"],native.WIDTHS)
            params = b.tree(shot["params"],lambda t:t[0])
            theta = a["theta"][i].astype(float)
            truth = cohort["theta"][i]
            np.testing.assert_array_equal(shot["theta"],theta)
            np.testing.assert_allclose(params["phi"].sigmoid().numpy(),theta,atol=1e-6)
            np.testing.assert_array_equal([shot["c"],shot["v"]],[a["c_rmse"][i],a["v_rmse"][i]])
            train_s = pack["standard"]["stage1_s"]+pack["standard"]["stage2_s"]
            np.testing.assert_allclose(train_s,a["elapsed_s"][i],rtol=1e-12)
            stats = b.statistics(y,ions[:k],np.broadcast_to(tau[:n],(k,n)).copy())
            np.testing.assert_array_equal(stats["mask"],valid)
            state={key:torch.as_tensor(val,dtype=torch.bool if key in ("mask","vmask") else torch.float32)
                   for key,val in stats.items()}
            grid=b.engine.ObsGrid(np.arange(n),290,2)
            loss=b.engine.Losses("cv",torch.float32,"cpu",obs=grid,w=b.W)
            pred=loss.c_observations(params,state).numpy()[valid].astype(float)
            D,t=b.errors(theta[None],truth[None],[lo],[hi])
            u=np.linspace(max(0.,lo)/2,min(2.,hi)/2,301)
            basis=np.column_stack(((1-u)**3,3*u*(1-u)**2,3*u*u*(1-u),u**3))
            tr=-.25+1.25*(basis@truth[4:])
            metrics=dict(D_rel_L2_pct=D[0],t_RMSE=t[0],t_rel_L2_pct=100*t[0]/np.sqrt(np.mean(tr**2)),
                         theta_RMSE=np.sqrt(np.mean((theta-truth)**2)))
            for key,field in (("clean",clean),("noisy",y)):
                sq=(pred-field[valid])**2
                metrics[f"c_rmse_{key}_mM"]=3000*np.sqrt(sq.mean())
                metrics[f"c_rmse_wall_{key}_mM"]=3000*np.sqrt(np.column_stack([sq[:,:29],sq[:,-29:]]).mean())
            assert np.isfinite(list(metrics.values())).all()
            delta=abs(metrics["c_rmse_noisy_mM"]-shot["c"]*3000)
            max_difference=max(max_difference,delta)
            assert delta<0.003,(mid,k,delta)
            rows.append(dict(currents=k,material_id=mid,method="baseline",source="historical",
                             stage="final",steps=500,valid_frames=json.dumps(valid.sum(1).tolist()),
                             lo=lo,hi=hi,**metrics,v_rmse_nd=shot["v"],initialization_s=0.,
                             train_s=train_s,total_s=train_s,**{f"theta_{j}":v for j,v in enumerate(theta)}))
        if (i+1)%50==0:
            print(f"{i+1} of 300 material pairs verified",flush=True)
    rows.sort(key=lambda r:(r["currents"],r["material_id"]))
    assert len(rows)==600
    b.write_rows(ROOT/"historical.csv",rows)
    provenance=dict(
        n_records=len(rows),device_scoring="cpu",device_training="NVIDIA GeForce RTX 4090",
        reference="First 300 held-out IDs, original 500-update fits. Standard PINN from corrected-noisy seed-0 coefficient FNO, no anchor.",
        timing="Archived stage1_s + stage2_s. Rescoring excluded.",
        evaluation="Raw saved final fields replayed on CPU with original valid mask, two Gauss points per bin, 29 bins at either wall. Property scores use the published float32 GPU sigmoid coefficients over the noisy range clipped to [0,2].",
        maximum_noisy_c_rmse_discrepancy_mM=max_difference,archives=archives,
        code_sha256=b.digest(Path(__file__)),engine_sha256=b.digest(Path(b.engine.__file__)))
    (ROOT/"historical.json").write_text(json.dumps(provenance,indent=2)+"\n",encoding="utf-8")
    print("Largest CPU/GPU noisy field RMSE difference in mM",max_difference)
    for k in (1,3):
        print(k,{key:np.median([r[key] for r in rows if r["currents"]==k]) for key in
                 ("D_rel_L2_pct","t_RMSE","c_rmse_clean_mM","c_rmse_noisy_mM","c_rmse_wall_clean_mM","train_s")})


if __name__=="__main__":
    main()
