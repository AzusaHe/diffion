"""Frozen pilot protocol, expanded to the complete test split. Tested on RTX 4090."""
import sys, json, os, time, csv, argparse, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import balance, diffusion, baseline as b
import numpy as np
import torch

E=b.engine
original=E.c_point
Z=b.native.cohort()
K=(1,3)
ARMS=("balance_joint","balance_diffusion","fno_diffusion","baseline")
FNO={k:b.native.initializer("gaussian_noisy",k,"fno")[0].astype(float) for k in K}
assert len(Z["ids"])==389 and all(f.shape==(389,8) for f in FNO.values())
paths=[Path(__file__),*[HERE.parent/f for f in ("balance.py","diffusion.py","baseline.py")],
       Path(E.__file__),Path(b.native.__file__),b.native.INDEX,HERE.parent.parent/"c_only_fit"/"fit.py",
       *[b.native.HERE/f"corrected_noisy_results/grid290/seed0/gaussian_noisy__{k}__fno.npz" for k in K]]
signature={p.name:b.digest(p) for p in paths}
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
os.environ["DIFFION_PINN_GRAPHS"]="1"
graphs={arm:b.SingleFitGraphCache(max_graphs=1) for arm in ARMS}
def atomic(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n',encoding="utf-8")
    os.replace(tmp,path)

def one(i,k,arms):
    mid=int(Z["ids"][i])
    folder=HERE/"fits"/f"{k}current"
    folder.mkdir(parents=True,exist_ok=True)
    arms=[a for a in arms if a!="baseline" or i>=300]
    missing=[a for a in arms if not (folder/f"{mid:06d}_{a}.json").exists()]
    if not missing:return
    chosen=Z["chosen"][i]
    data,(mask,tau,io),sources=b.load_observations(mid,chosen,Z["iota"][i])
    n=int(mask[:k].sum(1).max())
    y=data["gaussian_noisy"][:k,:n]
    clean=data["clean"][:k,:n]
    valid,ii=mask[:k,:n],io[:k]
    tt=np.broadcast_to(tau[:n],(k,n)).copy()
    stats=b.statistics(y,ii,tt)
    np.testing.assert_array_equal(valid,stats["mask"])
    grid=E.ObsGrid(np.arange(n),290,2)
    archived=np.clip(FNO[k][i],1e-5,1-1e-5)
    for arm in missing:
        t0=time.perf_counter()
        E.c_point=diffusion.concentration if arm.endswith("diffusion") else original
        init=0.
        info=None
        theta=archived
        if arm.startswith("balance"):
            torch.cuda.synchronize()
            start=time.perf_counter()
            theta=np.clip(balance.initialize(mid,k,y.copy(),tt.copy(),ii.copy(),valid.copy(),theta.copy()),1e-5,1-1e-5)
            torch.cuda.synchronize()
            init=time.perf_counter()-start
            info=balance.log.pop()
        weights,diag,duration=b.train(mid,y,ii,theta,stats,grid,graphs[arm])
        rows=[]
        for step,stage in [(0,"initial"),(500,"final")]:
            metrics=b.score(weights[step],stats,grid,y,clean,valid,Z["theta"][i])
            np.testing.assert_allclose(metrics["c_rmse_noisy_mM"],3000*diag[step]["c"],atol=.003)
            train=duration if step else 0.
            row=dict(material_id=mid,currents=k,stage=stage,steps=step,valid_frames=json.dumps(valid.sum(1).tolist()),
                     **metrics,v_rmse_nd=diag[step]["v"],train_s=train,initialization_s=init,total_s=init+train)
            rows.append(row)
        meta=dict(arm=arm,index=i,material_id=mid,currents=k,current_indices=chosen[:k].tolist(),iota=ii.tolist(),
                  sources=sources,rows=rows,prefit=info,theta0=theta.tolist(),diagnostics=diag)
        name=folder/f"{mid:06d}_{arm}"
        tmp=name.with_suffix(".pt.tmp")
        torch.save(dict(weights=weights,**meta),tmp)
        os.replace(tmp,name.with_suffix(".pt"))
        atomic(name.with_suffix('.json'),meta)
        print(f"index={i+1}/389 id={mid} k={k} method={arm} total={duration+init:.3f}s elapsed={time.perf_counter()-t0:.3f}s",flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--currents',type=int,nargs='+',default=[1,3],choices=K)
    parser.add_argument('--methods',nargs='+',default=ARMS,choices=ARMS)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stop',type=int,default=389)
    args=parser.parse_args()
    path=HERE/"protocol.json"
    protocol=dict(test_ids=Z['ids'].tolist(),nested_test=300,arms=ARMS,signature=signature,training=b.native.training_settings('standard'),
        device=torch.cuda.get_device_name(),torch=str(torch.__version__),benchmark="corrected_grid_native_v1",
        steps=500,TF32=False,dtype="float32",timing="Same synchronized training and snapshots as the validation pilot. Time includes initialization for both integral arms. Offline training, FNO inference, velocity reconstruction, I/O and evaluation excluded. First 300 standard controls are archived.")
    if path.exists():
        assert json.loads(path.read_text())==json.loads(json.dumps(protocol))
    else:atomic(path,protocol)
    failed=[]
    try:
        for k in args.currents:
            for i in range(args.start,args.stop):
                try: one(i,k,args.methods)
                except Exception as exc:
                    failed.append((k,i,str(exc)))
                    traceback.print_exc()
                    if len(failed)>=4: raise
    finally:E.c_point=original
    if failed: raise RuntimeError(failed)
    print("All requested fits complete",flush=True)

if __name__=="__main__":main()
