"""Run the simultaneous collocation experiment. Only validation IDs used by default."""
import field
from field import np
import csv,hashlib,json,time,sys,os
from pathlib import Path
from functools import lru_cache
from jax_reference import scores,sha,rows,INDEX,BENCH
HERE=Path(__file__).resolve().parent
DATA=HERE.parents[4]/"latest_synthetic_ml/data"
NOISE=DATA/"Corrected_noisy_data/290_151_noised"
STARTS=HERE.parents[1]/"c_only_fit/frozen_c_pinn/starts.npz"

@lru_cache(None)
def cohort(split):
    assert split in ('val','test','validation')
    with np.load(INDEX) as z:
        sel=np.flatnonzero(z['split']==split[:3] if split!='test' else z['split']=='test')
        if split=='val':sel=sel[:8]
        ids,js,io,truth=[z[key][sel] for key in ('ids','chosen','iota','theta')]
        assert len(ids)==(389 if split=='test' else 8 if split=='val' else 156)
    starts={}
    for k in (1,3):
        path=HERE/'validation.npz' if split=='validation' else STARTS if split=='val' else INDEX.parent/f'grid290/seed0/gaussian_noisy__{k}__fno.npz'
        if split=='test':
            meta=json.loads(path.with_suffix('.json').read_text())
            assert meta['dataset_revision']=='corrected_grid_native_v1'
        with np.load(path) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            if split!='test':np.testing.assert_array_equal(z['current_indices'],js)
            starts[k]=np.clip(z[f'theta{k}' if split!='test' else 'theta'].astype(float),1e-5,1-1e-5)
    return ids,js,io,truth,starts

def read(split,i):
    ids,js,io,truth,starts=cohort(split)
    mid=int(ids[i])
    j=js[i]
    path,=NOISE.glob(f'*/samples/material_{mid:06d}.npz')
    with np.load(path) as z:
        np.testing.assert_array_equal(z['noise_seed'],[20261124,290,mid])
        np.testing.assert_array_equal(z['iota'][j],io[i])
        np.testing.assert_array_equal(z['x_faces_nd'],np.linspace(0,1,291))
        mask=z['valid_time_mask'][j].astype(bool)
        y=z['concentration_nd'][j].astype(float)
        ts=z['tau']
        dt=float(ts[1])
        np.testing.assert_allclose(ts,dt*np.arange(151),atol=1e-13)
        assert y.shape==(3,151,290) and np.isfinite(y[mask]).all()
        assert np.array_equal(mask,np.arange(151)<mask.sum(1)[:,None]) and mask.sum(1).min()>=2
    return mid,[(cur,v[m]) for cur,v,m in zip(io[i],y,mask)],dt,sha(path)

def scoring(split,i,k,theta,pred,data):
    ids,js,io,truth,starts=cohort(split)
    mid=int(ids[i])
    path,=(DATA/'clean').glob(f'*/samples/material_{mid:06d}.npz')
    with np.load(path) as z:
        j=js[i,:k]
        np.testing.assert_array_equal(z['iota'][j],io[i,:k])
        np.testing.assert_array_equal(np.r_[z['D_coefficients_01'],z['t_plus_coefficients_01']],truth[i])
        mask=z['valid_time_mask'][j].astype(bool)
        np.testing.assert_array_equal(mask.sum(axis=1),[len(y) for cur,y in data])
        clean=z['concentration_nd'][j][mask].reshape(-1,290,4).mean(-1,dtype=float)
    noisy=np.vstack([y for _,y in data])
    lo,hi=noisy.min(),noisy.max()
    d,t,tr,th=scores(theta,truth[i],lo,hi)
    z=dict(lo=lo,hi=hi,D_rel_L2_pct=d,t_RMSE=t,t_rel_L2_pct=tr,theta_RMSE=th)
    result=np.vstack(pred)
    for name,target in [('clean',clean),('noisy',noisy)]:
        sq=(result-target)**2
        z['c_rmse_'+name+'_mM']=3000*np.sqrt(sq.mean())
        z['c_rmse_wall_'+name+'_mM']=3000*np.sqrt(np.c_[sq[:,:29],sq[:,-29:]].mean())
    z.update(c_min=float(result.min()),c_max=float(result.max()),mass_defect=float(np.abs(result.mean(axis=1)-1).max()))
    return z

def run(split,i,k,settings,save=None,verbose=False):
    ids,js,io,truth,starts=cohort(split)
    mid,all_data,dt,digest=read(split,i)
    data=all_data[:k]
    start=starts[k][i]
    t0=time.perf_counter()
    theta,pred,hist,traj=field.fit(data,dt,start,**settings)
    elapsed=time.perf_counter()-t0
    if verbose:print(np.array(hist))
    metrics=scoring(split,i,k,theta,pred,data)
    assert np.isfinite(list(metrics.values())).all()
    result=dict(material_id=mid,currents=k,order_in_split=i+1,fit_s=elapsed,iterations=len(hist),
        residual_before_last=hist[-1][1],step_last=hist[-1][2],**metrics,
        **{f'theta_{l}':val for l,val in enumerate(theta)},valid_frames=json.dumps([len(y) for cur,y in data]),
        current_indices=json.dumps(js[i,:k].tolist()),noisy_sha256=digest)
    if save:
        f=save/f'{mid:06d}_{k}'
        np.savez(f.with_suffix('.npz'),theta=theta,history=np.array(hist),initial=start,**{f'z{a}':state[0] for a,state in enumerate(traj)})
        f.with_suffix('.tmp').write_text(json.dumps(result,allow_nan=False))
        os.replace(f.with_suffix('.tmp'),f.with_suffix('.json'))
    return result

def pilot(settings,save=None):
    for k in (1,3):
        rr=[]
        for i in range(8):
            r=run("val",i,k,settings,save)
            print(f"k={k} id={r['material_id']:2d} D={r['D_rel_L2_pct']:.4g} t={r['t_RMSE']:.4g} c={r['c_rmse_clean_mM']:.4g} time={r['fit_s']:.3f}s it={r['iterations']} resid={r['residual_before_last']:.2g} step={r['step_last']:.2g}",flush=True)
            rr.append(r)
        print("median",k,*[np.median([r[key] for r in rr]) for key in ('D_rel_L2_pct','t_RMSE','c_rmse_clean_mM','fit_s')],flush=True)
if __name__=='__main__':
    pilot(json.loads(sys.argv[1]) if len(sys.argv)>1 else {})
