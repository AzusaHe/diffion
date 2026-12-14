"""Verify the extended set of comparison fits on the matched 300. No optimization."""
import csv
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
p=here.parent/'pinn_improvement'
d=here.parents[1]/'clean_gaussian'
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def save(path,rr):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]))
        w.writeheader()
        w.writerows(rr)

M={'fno':'FNO start','baseline':'Standard PINN (FNO)','corr':'Correction PINN','anchor':'Anchored correction',
    'fno_diffusion':'Profile PINN (FNO)','weak':'Integral fit','balance_joint':'Standard PINN (integral)',
    'balance_diffusion':'Profile PINN (integral)','weak_v2':'Weighted integral fit',
    'bo':'Bayesian optimization','cmaes':'CMA-ES','nm':'Nelder–Mead','jax':'JAX L-BFGS-B',
    'linear':'Linear spectral control','no_prior':'Hybrid without penalty','tanh':'Conservative hybrid'}
with np.load(d/'corrected_noisy_results/material_index.npz') as z:
    ix=np.flatnonzero(z['split']=='test')[:300]
    ids,truth,chosen=[z[key][ix] for key in ('ids','theta','chosen')]
assert len(set(ids))==300
old=read(p/'precision/per_material.csv')
extra=read(p/'heldout/per_material.csv')
D,T,F='D_rel_L2_pct','t_RMSE','fit_s'
def byid(rs,k,m):
    r={(int(v['material_id'])):v for v in rs if v['method']==m and int(v['currents'])==k and v['benchmark300']=='1'}
    assert len(r)==300
    return [r[mid] for mid in ids]
def col(r,q):return np.array([float(v[q]) for v in r])
def theta(r):return np.stack([col(r,'theta_'+str(j)) for j in range(8)],axis=1)
def array(r,key):return np.array([json.loads(v[key]) for v in r])
out=[]; summary=[]; stats={}
for k in (1,3):
    ref=byid(old,k,'fno')
    start=theta(ref)
    lo,hi=col(ref,'lo'),col(ref,'hi')
    indices=array(ref,'current_indices')
    frames=array(ref,'valid_frames')
    np.testing.assert_array_equal(indices,chosen[:,:k])
    u=np.linspace(np.maximum(0,lo)/2,np.minimum(2,hi)/2,301).T
    a=1-u
    B=np.stack([a**3,3*u*a*a,3*a*u*u,u**3],axis=2)
    def curves(t):
        return .1*20**np.einsum('ijk,ik->ij',B,t[:,:4]),1.25*np.einsum('ijk,ik->ij',B,t[:,4:])-.25
    d0,t0=curves(truth)
    for m in M:
        if m in ('bo','cmaes','nm','corr','anchor'):
            if m in ('corr','anchor'):
                path=d/f'pinn290_refinement_results/gaussian_noisy__{k}__correction_w1__fno__anchor{int(m=="anchor")}.npz'
            else:
                path=d/f'corrected_noisy_results/derivative_free_290/gaussian_noisy__{k}__{m}_fno.npz'
            with np.load(path,allow_pickle=False) as f:
                for key,expected in (('ids',ids),('valid_frames',frames),('current_indices',indices),('lo',lo),('hi',hi),('theta0',start),('theta_true',truth)):
                    np.testing.assert_allclose(f[key],expected,atol=(1.2e-7 if key=='theta0' else 1.e-12),rtol=0,err_msg=f'{k}, {m}, {key}')
                if m in ('corr','anchor'):
                    assert np.all(f['total_updates']==500)
                pred,times=f['theta'],f['elapsed_s']
            rs=None
        else:
            more=m in ('weak','balance_joint','fno_diffusion')
            rs=byid(extra if more else old,k,m)
            for key,expected in (('lo',lo),('hi',hi)):
                np.testing.assert_array_equal(col(rs,key),expected)
            for key,expected in (('valid_frames',frames),('current_indices',indices)):
                np.testing.assert_array_equal(array(rs,key),expected)
            assert all(row['noisy_sha256']==r['noisy_sha256'] for row,r in zip(rs,ref))
            pred=theta(rs)
            times=col(rs,'total_s' if more else 'fit_s') if m!='fno' else None
        assert pred.shape==(300,8) and np.all((pred>=0)&(pred<=1))
        if m!='fno':
            assert np.all(np.isfinite(times)) and np.min(times)>0
        d1,t1=curves(pred)
        errD=100*np.linalg.norm(d1-d0,axis=1)/np.linalg.norm(d0,axis=1)
        errT=np.sqrt(((t1-t0)**2).mean(axis=1))
        if rs:
            np.testing.assert_allclose(errD,col(rs,D),rtol=2e-7,atol=1e-8)
            np.testing.assert_allclose(errT,col(rs,T),rtol=2e-7,atol=1e-8)
        if m=='fno':base=errD,errT
        wins=int(((errD<base[0])&(errT<base[1])).sum()) if m!='fno' else ''
        s=dict(currents=k,method=m,label=M[m],n=300,both_below_start=wins)
        for q,v in ((D,errD),(T,errT),(F,times)):
            for level in (10,50,90):
                s[q+f'_p{level}']=np.percentile(v,level) if v is not None else ''
        for j,mid in enumerate(ids):
            out.append(dict(currents=k,method=m,material_id=mid,D_rel_L2_pct=errD[j],t_RMSE=errT[j],fit_s=times[j] if times is not None else ''))
        summary.append(s);stats[m,k]=s
        print(k,m,*(round(s[q+'_p50'],6) if s[q+'_p50']!='' else '-' for q in (D,T,F)),wins)
assert len(out)==9600
save(here/'matched_materials.csv',out)
save(here/'matched_summary.csv',summary)
print('Verified 9,600 rows on 300 matched materials with nested currents.')
