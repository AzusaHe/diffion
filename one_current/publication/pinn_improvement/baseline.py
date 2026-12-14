"""Paired validation experiment. Run this file for the production 500-step PINN.

Use run('other', initializer) for the identical solver from a different estimate.
The initializer receives only the material ID, number of currents, native noisy
observations, times, dimensionless currents, validity mask and saved FNO start.
"""
import cProfile  # Load stdlib profile before adding benchmark directories.
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "c_only_fit"
sys.path.insert(0, str(PILOT))
from fit import WIDTHS, digest, engine, load_observations, native, write_rows
from one_current.clean_gaussian.pinn_benchmark import statistics
from one_current.clean_gaussian.report import errors
from one_current.pinn_runs.single_fit_graph import SingleFitGraphCache

W = dict(data=1., vdata=1., pde=100., vol=100., bc=100.)
ARCHIVE = PILOT / "frozen_c_pinn" / "starts.npz"


def tree(p, fn):
    return engine._rebuild(p, iter(fn(x) for x in engine._leaves(p)))


@torch.no_grad()
def score(weights, stats, grid, y, clean, valid, truth):
    """Use clean observations and true material parameters only here."""
    p = tree(weights, lambda a: a[0].to("cuda"))
    state = {key: torch.tensor(val, device="cuda", dtype=torch.bool if key in ("mask","vmask")
                               else torch.float32) for key,val in stats.items()}
    loss = engine.Losses("cv",torch.float32,"cuda",obs=grid,w=W)
    pred = loss.c_observations(p,state).cpu().numpy()[valid].astype(float)
    theta = p["phi"].sigmoid().cpu().numpy().astype(float)
    lo,hi = float(np.nanmin(y)),float(np.nanmax(y))
    d,t = errors(theta[None],truth[None],[lo],[hi])
    u = np.linspace(max(0.,lo)/2.,min(2.,hi)/2.,301)
    b = np.stack(((1-u)**3,3*u*(1-u)**2,3*u**2*(1-u),u**3),axis=-1)
    t_true = -.25+1.25*(b@truth[4:])
    metrics = dict(lo=lo,hi=hi,D_rel_L2_pct=d[0],t_RMSE=t[0],
                   t_rel_L2_pct=100*t[0]/np.sqrt(np.mean(t_true**2)),
                   theta_RMSE=np.sqrt(np.mean((theta-truth)**2)))
    metrics.update({f"theta_{j}":value for j,value in enumerate(theta)})
    for key,field in (("clean",clean),("noisy",y)):
        square = (pred-field[valid])**2
        metrics[f"c_rmse_{key}_mM"] = 3000*np.sqrt(square.mean())
        metrics[f"c_rmse_wall_{key}_mM"] = 3000*np.sqrt(np.concatenate(
            [square[:,:29],square[:,-29:]],axis=1).mean())
    assert np.isfinite(list(metrics.values())).all()
    return {key:float(v) for key,v in metrics.items()}


def train(mid, y, io, theta, stats, grid, graph_cache):
    weights, diagnostics = {}, {}
    def capture(step, params, info):
        weights[step] = params
        diagnostics[step] = dict(c=float(info["c_rmse"][0]),v=float(info["v_rmse"][0]))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    results = engine.train_batch(
        y[None], io[None], theta[None], "cv", [mid], steps=500, lr=.001, phi_lr_mult=.1,
        w=W, rng_seed=0, n_res=64, n_times=6, n_cells=12, log_every=5000,
        dtype=torch.float32, device="cuda", width=WIDTHS[1:-1], depth=3,
        fit_steps=0, fit_v=True, obs=grid, observation_stats=[stats], graph_cache=graph_cache,
        snapshot_steps=(0,375,500), snapshot_callback=capture)
    torch.cuda.synchronize()
    seconds = time.perf_counter()-t0
    assert results[0]["steps"] == results[0]["evals"] == 500
    assert not results[0]["stopped_by_wall"] and set(weights)=={0,375,500}
    return weights, diagnostics, seconds


def run(name="baseline", starts=None):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    os.environ["DIFFION_PINN_GRAPHS"]="1"
    dest=ROOT / name
    dest.mkdir(parents=True,exist_ok=True)
    with np.load(native.INDEX) as z:
        val=np.flatnonzero(z["split"]=="val")[:8]
        ids,chosen,ions,truth=[z[key][val] for key in ("ids","chosen","iota","theta")]
        assert not set(ids) & set(z["ids"][z["split"]=="test"])
    with np.load(ARCHIVE) as z:
        np.testing.assert_array_equal(z["ids"],ids)
        fno={k:z[f"theta{k}"].astype(float) for k in (1,3)}
    protocol=dict(ids=ids.tolist(),current_indices=chosen.tolist(),method=name,
        data="first eight validation materials, native corrected noisy 290 x 151, valid frames only",
        settings=native.training_settings("standard"),steps=500,weights=W,
        timing="Synchronized train_batch seconds including Adam, graph setup/reuse and snapshots at 0, 375 and 500. Initialization covers custom callback only. Excludes archived FNO inference, I/O, velocity reconstruction, evaluation and saving.",
        evaluation="Observed noisy range clipped to [0,2], 301 uniform points. Clean 1160-cell field rebinned to 290 for evaluation. Walls are outer 29 bins on each side.",
        start_sha256=digest(ARCHIVE),index_sha256=digest(native.INDEX),
        code_sha256=digest(Path(__file__)),solver_sha256=digest(Path(engine.__file__)),
        device=torch.cuda.get_device_name(),torch=str(torch.__version__),dtype="float32",tf32=False)
    (dest/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8")
    graph_cache=SingleFitGraphCache(max_graphs=2)
    rows=[]
    for i,mid_np in enumerate(ids):
        mid=int(mid_np)
        values,(mask,tau,io),sources=load_observations(mid,chosen[i],ions[i])
        for k in (1,3):
            num=int(mask[:k].sum(1).max())
            y=values["gaussian_noisy"][:k,:num]
            valid=mask[:k,:num]
            times=np.broadcast_to(tau[:num],(k,num)).copy()
            ii=io[:k]
            stats=statistics(y,ii,times)
            np.testing.assert_array_equal(stats["mask"],valid)
            grid=engine.ObsGrid(np.arange(num),290,2)
            theta=np.clip(fno[k][i],1e-5,1.-1e-5)
            overhead=0.
            if callable(starts):
                torch.cuda.synchronize()
                t0=time.perf_counter()
                theta=starts(mid,k,y.copy(),times.copy(),ii.copy(),valid.copy(),theta.copy())
                torch.cuda.synchronize()
                overhead=time.perf_counter()-t0
            elif starts is not None:
                theta=starts[mid,k]
            theta=np.asarray(theta,dtype=float)
            assert theta.shape==(8,) and np.all((theta>=0)&(theta<=1))
            theta=np.clip(theta,1e-5,1.-1e-5)
            path=dest/f"material_{mid:06d}_{k}current.pt"
            settings=dict(mid=mid,k=k,sources=sources,current_indices=chosen[i,:k].tolist(),
                          theta0=theta.tolist(),code_sha256=protocol["code_sha256"],
                          solver_sha256=protocol["solver_sha256"])
            if path.exists():
                saved=torch.load(path,map_location="cpu",weights_only=True)
                assert saved["settings"]==settings
                rows.extend(saved["rows"])
            else:
                weights,diag,seconds=train(mid,y,ii,theta,stats,grid,graph_cache)
                for step,stage in ((0,"initial"),(500,"final")):
                    metrics=score(weights[step],stats,grid,y,values["clean"][:k,:num],valid,truth[i])
                    np.testing.assert_allclose(metrics["c_rmse_noisy_mM"],3000*diag[step]["c"],atol=.003)
                    train_s=seconds if step else 0.
                    rows.append(dict(material_id=mid,currents=k,stage=stage,steps=step,
                        valid_frames=json.dumps(valid.sum(axis=1).tolist()),**metrics,
                        v_rmse_nd=diag[step]["v"],train_s=train_s,initialization_s=overhead,total_s=overhead+train_s))
                tmp=path.with_suffix(".tmp.pt")
                torch.save(dict(settings=settings,weights=weights,diagnostics=diag,rows=rows[-2:]),tmp)
                os.replace(tmp,path)
            write_rows(dest/"measurements.csv",rows)
            print(f"{name} {mid} k={k} {rows[-1]['train_s']:.3f}s D={rows[-1]['D_rel_L2_pct']:.4f}% "
                  f"t={rows[-1]['t_RMSE']:.6f} clean c={rows[-1]['c_rmse_clean_mM']:.3f} mM",flush=True)
    assert len(rows)==32
    return rows


if __name__=="__main__":
    run()
