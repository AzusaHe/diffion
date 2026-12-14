import weak_fit as wf
import numpy as np
import csv
import time
from pathlib import Path
import local_cov
OUTPUT = Path(__file__).resolve().parent
PROJECT = OUTPUT.parents[5]
SOURCE=PROJECT/'latest_synthetic_ml/data/Corrected_noisy_data/290_151_noised'
INDEX=OUTPUT.parents[3]/'clean_gaussian/corrected_noisy_results/material_index.npz'
ARCHIVE=OUTPUT.parents[2]/'c_only_fit/frozen_c_pinn/starts.npz'


def inputs():
    with np.load(INDEX) as z:
        sel=np.flatnonzero(z['split']=='val')[:8]
        ids,chosen,io,truth=[z[k][sel] for k in ('ids','chosen','iota','theta')]
    np.testing.assert_array_equal(ids,[16,23,24,31,40,77,78,86])
    with np.load(ARCHIVE) as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['current_indices'],chosen)
        fno={k:z['theta'+str(k)] for k in [1,3]}
    for r,mid in enumerate(ids):
        path,=SOURCE.glob(f'*/samples/material_{mid:06d}.npz')
        with np.load(path) as z:
            np.testing.assert_array_equal(z['noise_seed'],[20261124,290,mid])
            np.testing.assert_array_equal(z['iota'][chosen[r]],io[r])
            mask=z['valid_time_mask'][chosen[r]]
            y=z['concentration_nd'][chosen[r]].astype(float)
            np.testing.assert_array_equal(np.isfinite(y).all(-1),mask)
            assert y.shape==(3,151,290)
            tau=np.tile(z['tau'].astype(float),(3,1))
        yield int(mid),y,tau,io[r],mask,truth[r],{k:fno[k][r] for k in (1,3)}


def score(y,truth,S):
    lo=max(0.,np.nanmin(y))
    hi=min(2.,np.nanmax(y))
    B=wf.basis(np.linspace(lo,hi,301))
    d,ref=(np.exp(wf.LOG20*(B@z[:4])) for z in (S,truth))
    D=100*np.linalg.norm(d-ref)/np.linalg.norm(ref)
    t=np.sqrt(np.mean((1.25*(B@(S[4:]-truth[4:])))**2))
    return D,t


def sweep(params,variants):
    all_data=list(inputs())
    for nq,sqrt in params:
        matrices={mid:[wf.matrices(y[m],t[m],i,max(v[2] for v in variants),nq,sqrt) for y,t,i,m in zip(Y,T,io,mask)] for mid,Y,T,io,mask,truth,fno in all_data}
        for drop,prior,n_modes,extra in variants:
            acc=[]
            for mid,y,t,io,mask,truth,fno in all_data:
                err=[]
                for k in (1,3):
                    M=np.vstack([wf.whiten(raw,fno[k],drop,True,extra,n_modes) for raw in matrices[mid][:k]])
                    result=wf.estimate(M,fno[k],prior)
                    err.extend(score(y[:k],truth,result.x))
                acc.append(err)
            res=np.array(acc)
            print(f'{nq=} {sqrt=} {drop=} {prior=:.2g} {n_modes=} {extra=}   medians '+ ' '.join(f'{v:8.5f}' for v in np.median(res,axis=0))+'  means '+' '.join(f'{v:8.5f}' for v in np.mean(res,axis=0)),flush=True)


def main(variant,model,**settings):
    rows=[]
    for mid,y,t,io,mask,truth,fno in inputs():
        for k in (1,3):
            start=time.perf_counter()
            fit=model.fit(y[:k],t[:k],io[:k],mask[:k],fno[k],**settings)
            tt=time.perf_counter()-start
            d,tp=score(y[:k],truth,fit.x)
            rows.append(dict(material_id=mid,currents=k,D_rel_L2_pct=d,t_RMSE=tp,seconds=tt,nfev=getattr(fit,'total_nfev',fit.nfev),
                             **{f'theta_{j}':v for j,v in enumerate(fit.x)}))
            print(mid,k,f'{d:.4f}% {tp:.6f} {tt:.4f}s',flush=True)
    for k in (1,3):
        a=np.array([[r['D_rel_L2_pct'],r['t_RMSE'],r['seconds']] for r in rows if r['currents']==k])
        print(k,'median',np.median(a,axis=0),'mean',a.mean(axis=0))
    with (OUTPUT/f'{variant}_validation.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    main('weak',wf)
    main('local_cov',local_cov)
