"""Validate rows, match on material, and compute paired bootstrap summaries."""
from experiment import *
from test_split import ARMS
D,T='D_rel_L2_pct','t_RMSE'
C,W='c_rmse_clean_mM','c_rmse_wall_clean_mM'
METRICS=(D,T,'t_rel_L2_pct','theta_RMSE',C,W,'c_rmse_noisy_mM','fit_s','iterations')
methods=('fno','baseline','balance_diffusion','weak_v2','linear','no_prior','tanh','jax')
def save(p,rr):
    with (HERE/p).open('w',newline='',encoding='utf-8') as stream:
        out=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rr for k in r)))
        out.writeheader()
        out.writerows(rr)

def files(folder):
    return [json.loads(p.read_text()) for p in (HERE/folder).glob('??????_?.json')]

def load():
    ids,js,io,truth,starts=cohort('test')
    lookup={int(mid):i for i,mid in enumerate(ids)}
    groups={}
    old=rows(HERE.parent/'heldout/per_material.csv')
    for m in methods:
        if m in ARMS:
            directory='test_'+m
            meta=json.loads((HERE/directory/'protocol.json').read_text())
            assert meta['settings']==ARMS[m] and meta['ids']==ids.tolist()
            assert meta['hashes']['field.py']==sha(HERE/'field.py')
            rr=files(directory)
        elif m=='jax':rr=rows(HERE/'jax_reference.csv')
        elif m=='weak_v2':rr=rows(HERE/'weak/heldout_weak.csv')
        else:rr=[r for r in old if r['method']==m]
        pairs={(int(r['material_id']),int(r['currents'])):r for r in rr}
        assert len(rr)==len(pairs)==(600 if m=='jax' else 778)
        assert set(pairs)=={(int(mid),k) for mid in ids[:300 if m=='jax' else 389] for k in (1,3)}
        groups[m]=pairs
    records=[]
    for m in methods:
        for key,r in groups[m].items():
            mid,k=key
            i=lookup[mid]
            ref=groups['fno'][key]
            assert (float(r['lo']),float(r['hi']))==(float(ref['lo']),float(ref['hi']))
            if m!='jax':
                assert r['noisy_sha256']==ref['noisy_sha256']
                assert json.loads(r['current_indices'])==js[i,:k].tolist()
                assert json.loads(r['valid_frames'])==json.loads(ref['valid_frames'])
            if m in ARMS:
                assert r['mass_defect']<1e-12 and r['order_in_split']==i+1
            p=np.array([float(r[f'theta_{j}']) for j in range(8)])
            assert np.all((p>=0)&(p<=1))
            res=scores(p,truth[i],float(r['lo']),float(r['hi']))
            np.testing.assert_allclose(res,[float(r[q]) for q in METRICS[:4]],atol=1e-8,rtol=1e-7)
            d=dict(method=m,currents=k,material_id=mid,order_in_split=i+1,benchmark300=int(i<300),
                   lo=r['lo'],hi=r['hi'],valid_frames=ref['valid_frames'],current_indices=ref['current_indices'],
                   noisy_sha256=ref['noisy_sha256'])
            for name in METRICS:
                val=r.get(name,'')
                if name=='fit_s' and m in ('baseline','balance_diffusion'): val=r['total_s']
                if name=='iterations': val=r.get('iterations',r.get('nfev',r.get('steps','')))
                d[name]=float(val) if val!='' else ''
            for name in ('converged','residual_final','field_parameters','status','min_collocation_c','max_collocation_c','mass_defect'):
                d[name]=r.get(name,'')
            d.update({f'theta_{j}':val for j,val in enumerate(p)})
            records.append(d)
    records.sort(key=lambda r:(r['currents'],r['order_in_split'],methods.index(r['method'])))
    save('per_material.csv',records)
    return records

def stats(records):
    out=[];paired=[]
    for n in (300,389):
        for k in (1,3):
            rng=np.random.default_rng(236000+k+n)
            ix=rng.integers(0,n,size=(5000,n))
            groups={}
            for m in methods:
                if n==389 and m=='jax':continue
                group=[r for r in records if r['currents']==k and r['method']==m and r['order_in_split']<=n]
                assert [r['order_in_split'] for r in group]==list(range(1,n+1))
                info=dict(n=n,currents=k,method=m)
                groups[m]={}
                for q in METRICS:
                    vals=[r[q] for r in group if r[q]!='']
                    if not vals:continue
                    if m=='jax' and k==3 and q=='iterations':
                        assert len(vals)==296
                        continue
                    assert len(vals)==n and np.isfinite(vals).all()
                    groups[m][q]=np.array(vals)
                    info['median_'+q]=np.median(vals)
                    info['mean_'+q]=np.mean(vals)
                    info['p90_'+q]=np.percentile(vals,90)
                    info['max_'+q]=np.max(vals)
                if m in ARMS:
                    info['n_converged']=sum(r['converged'] for r in group)
                    info['max_residual']=max(r['residual_final'] for r in group)
                out.append(info)
                print(n,k,m,*[round(info.get('median_'+q,0),7) for q in (D,T,C,W,'fit_s')])
            for m,A in groups.items():
                if m=='tanh': continue
                B=groups['tanh']
                for q in [D,T,C,W,'fit_s']:
                    if q not in A:continue
                    delta=B[q]-A[q]
                    ci=np.percentile(np.median(delta[ix],axis=1),[2.5,97.5])
                    diff_med=np.percentile(np.median(B[q][ix],axis=1)-np.median(A[q][ix],axis=1),[2.5,97.5])
                    paired.append(dict(n=n,currents=k,reference=m,metric=q,tanh_lower=int((delta<0).sum()),
                       both_properties_lower=int(((B[D]<A[D])&(B[T]<A[T])).sum()),median_paired_delta=np.median(delta),
                       paired_lo=ci[0],paired_hi=ci[1],difference_of_medians=np.median(B[q])-np.median(A[q]),
                       diff_median_lo=diff_med[0],diff_median_hi=diff_med[1]))
    save('summary.csv',out)
    save('paired.csv',paired)
    v=[]
    for folder in ('v_default','v_dense','v_control','v_unregularized'):
        raw=files(folder)
        for n in (8,156):
            for k in (1,3):
                rr=[r for r in raw if r['order_in_split']<=n and r['currents']==k]
                assert len(rr)==n
                v.append(dict(folder=folder,n=n,currents=k,**{q:np.median([r[q] for r in rr]) for q in METRICS}))
    save('validation_summary.csv',v)
if __name__=='__main__':stats(load())
