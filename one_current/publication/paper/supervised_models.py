"""Matched one-current direct prediction results for Table 2; no training."""
from pathlib import Path
import json, csv
import numpy as np
here=Path(__file__).resolve().parent
p=here.parents[1]/'clean_gaussian/corrected_noisy_results'
z=np.load(p/'material_index.npz')
mask=z['split']=='test'
ids=z['ids'][mask][:300]
truth=z['theta'][mask][:300].astype(float)
with (here.parent/'analysis/matched_materials.csv').open(encoding='utf-8-sig') as f:
    saved={int(r['material_id']):r for r in csv.DictReader(f) if r['method']=='fno' and r['currents']=='1'}
assert sorted(saved)==sorted(ids.tolist())
results=[]; scores=[]
for m in ['fno','conv_mlp']:
    prefix=p/'grid290/seed0'/('gaussian_noisy__1__'+m)
    d=np.load(prefix.with_suffix('.npz'))
    a=json.loads(prefix.with_suffix('.json').read_text(encoding='utf8'))
    np.testing.assert_array_equal(ids,d['ids'][:300])
    lo,hi=(np.clip(d[key][:300].astype(float),0,2) for key in ['lo','hi'])
    if m=='fno': bounds=lo,hi
    else: np.testing.assert_array_equal((lo,hi),bounds)
    u=np.linspace(lo,hi,301,axis=1)*0.5
    B=np.stack([(1-u)**3,3*u*(1-u)**2,3*u*u*(1-u),u**3],axis=2)
    def curves(x):
        return 0.1*20**np.einsum('ijk,ik->ij',B,x[:,:4]),1.25*np.einsum('ijk,ik->ij',B,x[:,4:])-.25
    D,t=curves(truth); Dh,th=curves(d['theta'][:300].astype(float))
    e=100*np.linalg.norm(Dh-D,axis=1)/np.linalg.norm(D,axis=1)
    q=np.sqrt(np.mean((th-t)**2,axis=1))
    if m=='fno':
        print('max FNO differences vs Figure 1',np.max(abs(e-[float(saved[j]['D_rel_L2_pct']) for j in ids])),np.max(abs(q-[float(saved[j]['t_RMSE']) for j in ids])))
    scores.append(np.column_stack([e,q]))
    results.append(dict(model=m,N=len(e),D_median_pct=np.median(e),t_RMSE_median=np.median(q),train_s=a['train_s'],infer_ms=1000*a['test_s']/a['n_test'],parameters=a['parameters'],epoch=a['best_epoch']))
print(results)
print('FNO lower D, t, both:',(scores[0]<scores[1]).sum(axis=0),(scores[0]<scores[1]).all(axis=1).sum())
with (here/'supervised_models.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
