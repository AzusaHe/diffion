from pathlib import Path
import csv,json
import numpy as np
here=Path(__file__).resolve().parent
def read(p):
    with open(p,encoding='utf-8-sig') as f: return list(csv.DictReader(f))
code=['fno','baseline','bo','cmaes','nm','jax','no_prior']
label=['FNO','Standard PINN (FNO)','BO','CMA-ES','NM','L-BFGS-B','Hybrid method']
raw=read(here.parent/'analysis'/'matched_materials.csv')
pr=here.parent/'pinn_improvement/precision'
res=[r for r in read(pr/'per_material.csv') if r['currents']=='1' and r['method']=='no_prior' and r['benchmark300']=='1']
ids=[int(r['material_id']) for r in res]
assert len(ids)==len(set(ids))==300
m={(r['method'],int(r['material_id'])):r for r in raw if r['method'] in code and r['currents']=='1'}
assert len(m)==2100
def data(k,key):return np.array([float(m[k,i][key]) for i in ids])
d0=data('fno','D_rel_L2_pct')
t0=data('fno','t_RMSE')
lo=np.array([float(r['lo']) for r in res])*3
hi=np.array([float(r['hi']) for r in res])*3
order=(hi-lo).argsort().reshape(4,75)
j=ids.index(239)
out={}
for k,name in zip(code,label):
    d,t=data(k,'D_rel_L2_pct'),data(k,'t_RMSE')
    sec=data(k,'fit_s') if k!='fno' else np.zeros(300)
    a,b=d<d0,t<t0
    stats=dict(label=name,nt=[int(np.sum(z)) for z in [a&b,a&~b,~a&b,~a&~b]],
        d=np.percentile(d,[10,50,90]).tolist(),t=np.percentile(t,[10,50,90]).tolist(),
        seconds=np.percentile(sec,[10,50,90]).tolist(),
        quartiles=[f'{np.median(d[ix]):.3f} / {np.median(t[ix]):.5f}' for ix in order],
        sample=[float(d[j]),float(t[j])])
    out[k]=stats
    print(k,stats['nt'],stats['quartiles'],stats['sample'])
for metric in ['D_rel_L2_pct','t_RMSE']:
    diff=data('no_prior',metric)-data('jax',metric)
    print(metric,(diff<0).sum())
(here/'seven_results.json').write_text(json.dumps(out,indent=2))
