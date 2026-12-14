"""Evaluate the validation-selected weak estimator on the 389 test materials."""
import weak_fit
from weak_fit import np
import csv, json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from experiment import cohort, read
from jax_reference import scores, sha, rows, INDEX

SETTINGS = dict(modes=8,nq=6,sqrt=True,drop=0,prior=1e-4)


def main():
    ids,js,io,truth,starts=cohort('test')
    assert len(set(ids))==389
    base={(int(r['material_id']),int(r['currents'])):r
          for r in rows(HERE.parents[1]/'heldout/per_material.csv') if r['method']=='fno'}
    assert len(base)==778
    records=[]
    for i,ix in enumerate(ids):
        mid,data,dt,digest=read('test',i)
        assert mid==ix
        y=[v for cur,v in data]
        tau=[np.arange(len(v),dtype=float)*dt for v in y]
        mask=[np.ones(len(v),dtype=bool) for v in y]
        for k in (1,3):
            starter=starts[k][i]
            p=base[mid,k]
            np.testing.assert_allclose(starter,[float(p[f'theta_{a}']) for a in range(8)],atol=1.1e-5,rtol=0.)
            assert digest==p['noisy_sha256']
            assert js[i,:k].tolist()==json.loads(p['current_indices'])
            assert [len(v) for v in y[:k]]==json.loads(p['valid_frames'])
            t0=time.perf_counter()
            opt=weak_fit.fit(y[:k],tau[:k],io[i,:k],mask[:k],starter,**SETTINGS)
            elapsed=time.perf_counter()-t0
            theta=opt.x
            obs=np.vstack(y[:k])
            lo,hi=float(obs.min()),float(obs.max())
            assert (lo,hi)==(float(p['lo']),float(p['hi']))
            d,t,tr,th=scores(theta,truth[i],lo,hi)
            assert np.isfinite([d,t,tr,th]).all() and np.all((theta>=0)&(theta<=1))
            records.append(dict(material_id=mid,currents=k,lo=lo,hi=hi,D_rel_L2_pct=d,
                t_RMSE=t,t_rel_L2_pct=tr,theta_RMSE=th,fit_s=elapsed,
                **{f'theta_{l}':v for l,v in enumerate(theta)},noisy_sha256=digest,
                valid_frames=p['valid_frames'],current_indices=p['current_indices'],order_in_split=i+1,
                nfev=opt.nfev,status=opt.status))
        if (i+1)%50==0:
            print('Finished',i+1,'of',len(ids),flush=True)
    assert len(records)==778
    path=HERE/'heldout_weak.csv'
    with path.with_suffix('.tmp').open('w',newline='',encoding='utf-8') as stream:
        out=csv.DictWriter(stream,fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)
    path.with_suffix('.tmp').replace(path)
    metadata=dict(settings=SETTINGS,split='test',n=389,
                  observations='Corrected Gaussian native 290 x 151. Use all valid frames, project onto conserved spatial mean, enforce exact initial state.',
                  timing='Single-threaded CPU wall seconds per inverse fit, including all matrix assembly, excluding cached FNO inference, I/O and scoring.',
                  hashes={p.name:sha(p) for p in (Path(__file__),Path(weak_fit.__file__),HERE.parent/'experiment.py',HERE.parent/'jax_reference.py',INDEX,path)})
    (HERE/'heldout_weak.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    for n in (300,389):
        for k in (1,3):
            group=[r for r in records if r['currents']==k and r['order_in_split']<=n]
            assert len(group)==n
            a=np.array([[r[key] for key in ('D_rel_L2_pct','t_RMSE','fit_s')] for r in group])
            print(n,k,'median',np.median(a,axis=0),'mean',np.mean(a,axis=0),'at nfev cap',sum(r['status']==0 for r in group))

if __name__=='__main__':
    main()
