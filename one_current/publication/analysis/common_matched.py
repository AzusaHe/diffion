"""Re-score the existing nested 1- and 3-current inverse fits on common support.

No solver calls or fitting.
"""
from pathlib import Path
import csv, json, hashlib
import numpy as np

OUT=Path(__file__).resolve().parent
repo=OUT.parents[1]/'clean_gaussian'
table=OUT.parent/'tables'
data=OUT.parent/'pinn_improvement/precision'
index=repo/'corrected_noisy_results/material_index.npz'
assert hashlib.sha256(index.read_bytes()).hexdigest()==json.loads((data/'protocols/test_tanh.json').read_text())['hashes'][index.name]

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,a):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)

with np.load(index) as z:
    sel=np.flatnonzero(z['split']=='test')[:300]
    ids,truth,chosen=[z[key][sel] for key in ['ids','theta','chosen']]
assert len(set(ids))==300
methods=['tanh','jax','linear','no_prior','weak_v2','balance_diffusion','baseline','fno']
source=[r for r in read(data/'per_material.csv') if r['benchmark300']=='1']
byid={(int(r['material_id']),r['method'],int(r['currents'])):r for r in source}
assert len(source)==len(byid)==300*2*len(methods)
metrics=['D_rel_L2_pct','t_RMSE','t_rel_L2_pct']
names=['D_relative_pct','t_RMSE','t_relative_pct']
K=(1,3)
def field(method,k,key):
    return np.array([float(byid[mid,method,k][key]) for mid in ids])

for i,mid in enumerate(ids):
    assert len({byid[mid,m,k]['noisy_sha256'] for m in methods for k in K})==1
    for k in K:
        for m in methods:
            assert json.loads(byid[mid,m,k]['current_indices'])==chosen[i,:k].tolist()
            assert int(byid[mid,m,k]['order_in_split'])==i+1
        assert len({byid[mid,m,k]['valid_frames'] for m in methods})==1
        for col in ('lo','hi'):
            assert len({float(byid[mid,m,k][col]) for m in methods})==1
    assert json.loads(byid[mid,'tanh',1]['valid_frames'])==json.loads(byid[mid,'tanh',3]['valid_frames'])[:1]

def rms(x):
    return np.sqrt((x*x).mean(-1))
def rescore(method,k,lo,hi):
    u=np.linspace(lo/2,hi/2,301).T
    q=1.-u
    b=np.stack([q**3,3*q*q*u,3*q*u*u,u**3],axis=2)
    pred=np.stack([field(method,k,'theta_'+str(j)) for j in range(8)],axis=1)
    def curves(x):
        d=20.0**np.einsum('imj,ij->im',b,x[:,:4])
        t=1.25*np.einsum('imj,ij->im',b,x[:,4:])-.25
        return d,t
    d,t=curves(pred); d0,t0=curves(truth)
    return 100*rms(d-d0)/rms(d0),rms(t-t0),100*rms(t-t0)/rms(t0)

L={k:np.maximum(0,field('jax',k,'lo')) for k in K}
H={k:np.minimum(2,field('jax',k,'hi')) for k in K}
assert np.all(L[3]<=L[1]) and np.all(H[3]>=H[1]) and np.all(H[1]>L[1])
print('median spans M',*[np.median((H[k]-L[k])*3) for k in K],'expanded',np.sum((L[3]<L[1])|(H[3]>H[1])))
own={}; common={}
for m in methods:
    for k in K:
        own[m,k]=rescore(m,k,L[k],H[k])
        common[m,k]=rescore(m,k,L[1],H[1])
        for j,metric in enumerate(metrics):
            np.testing.assert_allclose(own[m,k][j],field(m,k,metric),rtol=2e-7,atol=1e-8)
ref={r['metric']:r for r in read(table/'common_range_summary.csv') if r['domain']=='gaussian_noisy' and r['method']=='JAX from FNO'}
raw={int(r['material_id']):r for r in read(table/'common_range_materials.csv') if r['domain']=='gaussian_noisy' and r['method']=='JAX from FNO'}
for j,name in enumerate(names):
    a,b=common['jax',1][j],common['jax',3][j]
    assert (a>b).sum()==int(ref[name]['improved_three'])
    np.testing.assert_allclose([np.median(a),np.median(b),np.median(b-a)],[float(ref[name][key]) for key in ('one_median','three_median','median_paired_three_minus_one')],atol=1e-10,rtol=1e-9)
    for k in K:
        np.testing.assert_allclose(common['jax',k][j],[float(raw[mid][f'{name}_{k}current']) for mid in ids],atol=1.e-10,rtol=1.e-9)

pairs={(int(r['currents']),r['reference'],r['metric']):r for r in read(data/'paired.csv') if r['n']=='300'}
for k in K:
    boot=np.random.default_rng(236000+k+300).integers(0,300,size=(5000,300))
    for m in ('jax','linear','no_prior','weak_v2','balance_diffusion','baseline','fno'):
        both=((own['tanh',k][0]<own[m,k][0])&(own['tanh',k][1]<own[m,k][1])).sum()
        for j,metric in enumerate(metrics[:2]):
            a,b=own['tanh',k][j],own[m,k][j]
            r=pairs[k,m,metric]
            if m in ('jax','weak_v2','balance_diffusion','baseline','fno'):
                assert int(r['tanh_lower'])==int(np.sum(a<b))
                assert int(r['both_properties_lower'])==int(both)
            delta=a-b
            np.testing.assert_allclose([np.median(a)-np.median(b),np.median(delta)],[float(r['difference_of_medians']),float(r['median_paired_delta'])],atol=2e-8)
            if m=='jax':
                ci=np.percentile(np.median(a[boot],axis=1)-np.median(b[boot],axis=1),[2.5,97.5])
                np.testing.assert_allclose(ci,[float(r['diff_median_lo']),float(r['diff_median_hi'])],atol=1.e-10)
                print('tanh minus JAX gap',k,metric,np.median(a)-np.median(b),ci,'lower',int((a<b).sum()),int(both))
out=[]; mats=[]
for m in methods:
    wins=(common[m,3][0]<common[m,1][0])&(common[m,3][1]<common[m,1][1])
    for j,metric in enumerate(metrics):
        one,three=common[m,1][j],common[m,3][j]
        d=dict(method=m,n=300,metric=metric,one_median=np.median(one),three_common_median=np.median(three),three_own_median=np.median(own[m,3][j]),median_paired_delta_common=np.median(three-one),three_lower_common=int((three<one).sum()),both_lower_common=int(wins.sum()),three_lower_own=int((own[m,3][j]<one).sum()))
        out.append(d)
        if m in ('tanh','jax'):print(d)
    if m not in ('tanh','jax'):continue
    for i,mid in enumerate(ids):
        d=dict(material_id=mid,method=m,common_lo_M=3*L[1][i],common_hi_M=3*H[1][i],three_lo_M=3*L[3][i],three_hi_M=3*H[3][i])
        for j,metric in enumerate(metrics):
            d.update({f'one_{metric}':common[m,1][j][i],f'three_common_{metric}':common[m,3][j][i],f'three_own_{metric}':own[m,3][j][i]})
        mats.append(d)
save('common_matched_summary.csv',out);save('common_matched_materials.csv',mats)
print('Passed: own scores on 4800 fits, common JAX by material, archived hybrid-vs-JAX paired intervals.')
