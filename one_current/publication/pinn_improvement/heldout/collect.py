"""Aggregate matched test fits. Never substitutes pilot IDs, predictions, or timings."""
import argparse,csv,hashlib,json,os
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
METHODS=('fno','weak','baseline','balance_joint','fno_diffusion','balance_diffusion')
NAMES=('FNO only','Integral fit only','Standard PINN','Integral start, standard field','FNO start, diffusion profile','Integral start, diffusion profile')
FIELDS=('c_rmse_clean_mM','c_rmse_wall_clean_mM','c_rmse_noisy_mM','c_rmse_wall_noisy_mM','v_rmse_nd')
PROPS=('D_rel_L2_pct','t_RMSE','t_rel_L2_pct','theta_RMSE')
TIMES=('initialization_s','train_s','total_s')
KEYS=('currents','material_id','method','source','stage','steps','valid_frames','lo','hi',*PROPS,*FIELDS,*TIMES,*[f'theta_{j}' for j in range(8)])
COHORTS={'all389':slice(0,389),'benchmark300':slice(0,300),'additional89':slice(300,389)}
protocol = ROOT/'protocol.json'
if not protocol.exists():
    protocol = ROOT/'recorded_protocol.json'
ID=json.loads(protocol.read_text())['test_ids']
assert len(ID)==len(set(ID))==389

def read(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def save(name,rows):
    p=ROOT/name
    temp=p.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    os.replace(temp,p)

def extract(ks,partial):
    baseline={(int(r['currents']),int(r['material_id'])):r for r in read('historical.csv')}
    assert len(baseline)==600
    records=[]
    logs=[]
    for k in ks:
        for i,mid in enumerate(ID):
            arms=METHODS[3:] if i<300 else METHODS[2:]
            paths=[ROOT/'fits'/f'{k}current'/f'{mid:06d}_{a}.json' for a in arms]
            if partial and not all(path.exists() for path in paths):
                continue
            bundle={arm:json.loads(path.read_text()) for arm,path in zip(arms,paths)}
            assert all(x['index']==i and x['currents']==k and x['material_id']==mid and x['arm']==a for a,x in bundle.items())
            assert bundle['balance_joint']['theta0']==bundle['balance_diffusion']['theta0']
            ref=bundle['balance_joint']
            assert all(x['current_indices']==ref['current_indices'] and x['sources']==ref['sources'] for x in bundle.values())
            for a in ('balance_joint','balance_diffusion'):
                logs.append(dict(method=a,**bundle[a]['prefit'],init_s=bundle[a]['rows'][0]['initialization_s']))
            for a in METHODS:
                arm={'fno':'fno_diffusion','weak':'balance_joint'}.get(a,a)
                if arm=='baseline' and i<300:
                    row=baseline[k,mid].copy()
                else:
                    row=bundle[arm]['rows'][int(a not in ('fno','weak'))].copy()
                    row.update(method=a,source=arm)
                    if a in ('fno','weak'):
                        for field in FIELDS: row[field]=''
                assert int(row['steps'])==(0 if a in ('weak','fno') else 500)
                assert json.loads(row['valid_frames'])==json.loads(ref['rows'][0]['valid_frames'])
                for key in ('lo','hi'):
                    assert float(row[key])==ref['rows'][0][key]
                row={key:row[key] for key in KEYS}
                row.update(test_order=i+1,benchmark300=int(i<300),current_indices=json.dumps(ref['current_indices']),
                           iota=json.dumps(ref['iota']),span_M=3*(min(2,float(row['hi']))-max(0,float(row['lo']))),
                           noisy_sha256=ref['sources']['gaussian_noisy'],clean_sha256=ref['sources']['clean'])
                records.append(row)
    assert partial or len(records)==389*len(ks)*len(METHODS)
    assert records
    save('per_material.csv',records)
    save('integral_calls.csv',logs)
    return records

def summarize(records,ks):
    pairs=[];aggregate=[]
    for k in ks:
        for cohort,ix in COHORTS.items():
            ids=ID[ix]
            subset=[r for r in records if int(r['currents'])==k and int(r['material_id']) in ids]
            assert len(subset)==len(ids)*6
            mats={}
            for a in METHODS:
                rows=[r for r in subset if r['method']==a]
                assert [int(r['material_id']) for r in rows]==ids
                summary=dict(cohort=cohort,n=len(ids),currents=k,method=a,steps=rows[0]['steps'])
                mats[a]={}
                for key in (*PROPS,*FIELDS,*TIMES):
                    valid=key not in FIELDS or a not in ('weak','fno')
                    vals=np.array([float(r[key]) for r in rows]) if valid else None
                    if valid:
                        assert np.isfinite(vals).all()
                        mats[a][key]=vals
                    for what,func in [('median',np.median),('mean',np.mean),('p90',lambda v: np.percentile(v,90))]:
                        summary[what+'_'+key]=func(vals) if valid else None
                    if key in TIMES:summary['sum_'+key]=vals.sum()
                aggregate.append(summary)
            rng=np.random.default_rng(20261211+k)
            boot=rng.integers(0,len(ids),size=(5000,len(ids)))
            for ref in METHODS:
                for test in METHODS:
                    if test==ref:continue
                    A=mats[ref];B=mats[test]
                    pair=dict(cohort=cohort,n=len(ids),currents=k,reference=ref,candidate=test)
                    for key in (*PROPS,*FIELDS,*TIMES):
                        delta=B[key]-A[key] if key in A and key in B else None
                        pair[key+'_wins']=int((delta<0).sum()) if delta is not None else None
                        pair[key+'_ties']=int((delta==0).sum()) if delta is not None else None
                        pair[key+'_median_delta']=float(np.median(delta)) if delta is not None else None
                        if key in PROPS[:2]+FIELDS[:2]:
                            lo=hi=None
                            if delta is not None and (test,ref) in [('balance_diffusion','baseline'),('balance_diffusion','weak'),
                                ('balance_diffusion','balance_joint'),('fno_diffusion','baseline'),('weak','fno'),('balance_joint','baseline')]:
                                lo,hi=np.percentile(np.median(delta[boot],axis=1),[2.5,97.5])
                            pair[key+'_ci025']=lo; pair[key+'_ci975']=hi
                    pair['both_D_t_wins']=int(((B[PROPS[0]]<A[PROPS[0]])&(B[PROPS[1]]<A[PROPS[1]])).sum())
                    pairs.append(pair)
    save('aggregate.csv',aggregate);save('paired.csv',pairs)
    for r in aggregate:
        if r['cohort']!='additional89':
            print(r['cohort'],r['currents'],r['method'],*[f"{r['median_'+key]:.6g}" if r["median_"+key] is not None else '-' for key in (*PROPS[:2],*FIELDS[:2],*TIMES)])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--one', action='store_true')
    ap.add_argument('--partial',action='store_true')
    args=ap.parse_args()
    ks=(1,) if args.one else (1,3)
    records=extract(ks,args.partial)
    print(len(records),'paired material records')
    if not args.partial: summarize(records,ks)
