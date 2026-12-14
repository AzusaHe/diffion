"""Frozen test protocol selected from the validation sweep."""
from experiment import *
from concurrent.futures import ProcessPoolExecutor
import scipy, platform
DEFAULT=dict(n=26,a=1.5,extra=32,sub=1,order=4,iters=20,ridge=.003)
ARMS={'tanh':DEFAULT,'linear':dict(DEFAULT,a=0.),'no_prior':dict(DEFAULT,ridge=0.)}
def one(args):
    i,k,arm=args
    directory=HERE/('test_'+arm)
    mid=cohort('test')[0][i]
    path=directory/f'{mid:06d}_{k}.json'
    if path.exists():
        r=json.loads(path.read_text())
        if 'residual_final' in r:return r
    cfg=ARMS[arm]
    r=run("test",i,k,cfg,directory)
    _,data,dt,sh=read('test',i)
    assert r['noisy_sha256']==sh
    t,ix,co=field.mesh(cfg['extra'],cfg['sub'],cfg['order'],dt)
    residual=0.
    min_c,max_c=1.,1.
    nweights=0
    with np.load(path.with_suffix('.npz')) as z:
        assert np.array_equal(z['initial'],cohort('test')[4][k][i])
        theta=z['theta']
        assert np.all((theta>=0)&(theta<=1))
        for l,(cur,y) in enumerate(data[:k]):
            h=z[f'z{l}']
            assert h.shape==(ix[len(y)-1],cfg['n'])
            nweights+=h.size
            c=field.spatial(h,cfg['a'])[1]
            min_c=min(min_c,float(c.min()))
            max_c=max(max_c,float(c.max()))
            defect=field.system(h,co[:len(h)],cur,theta,cfg['a'])[0]
            residual=max(residual,float(abs(defect).max()))
    r.update(residual_final=residual,min_collocation_c=min_c,max_collocation_c=max_c,
             field_parameters=int(nweights),converged=bool(residual<1e-7 and r['step_last']<1.e-6))
    path.with_suffix('.tmp').write_text(json.dumps(r,allow_nan=False))
    os.replace(path.with_suffix('.tmp'),path)
    return r

def main():
    split='test'
    ids=cohort('test')[0]
    assert len(ids)==389 and not set(ids)&set(cohort('validation')[0])
    workers=6
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for arm,cfg in ARMS.items():
            d=HERE/('test_'+arm)
            d.mkdir(exist_ok=True)
            paths=[Path(__file__),HERE/'field.py',HERE/'experiment.py',HERE/'jax_reference.py',INDEX,
                   *[INDEX.parent/f'grid290/seed0/gaussian_noisy__{k}__fno.npz' for k in (1,3)]]
            protocol=dict(method=arm,settings=cfg,split=split,ids=ids.tolist(),hashes={p.name:sha(p) for p in paths},
                 source="Corrected_noisy_data/290_151_noised",workers=workers,numpy=np.__version__,scipy=scipy.__version__,
                 python=platform.python_version(),timing="CPU worker fit, cached FNO, excludes loading, scoring and output. One BLAS thread per worker.")
            pp=d/'protocol.json'
            if pp.exists():assert json.loads(pp.read_text())==protocol
            else:pp.write_text(json.dumps(protocol,indent=2))
            for k in (1,3):
                rr=[]
                t0=time.perf_counter()
                for j,r in enumerate(pool.map(one,[(i,k,arm) for i in range(len(ids))])):
                    rr.append(r)
                    if (j+1)%100==0:print(arm,k,j+1,flush=True)
                print(arm,k,len(rr),round(time.perf_counter()-t0,1),'s elapsed, converged',sum(r['converged'] for r in rr),
                       'median',*[np.median([r[key] for r in rr]) for key in ('D_rel_L2_pct','t_RMSE','c_rmse_clean_mM','fit_s')],flush=True)
if __name__=='__main__':main()
