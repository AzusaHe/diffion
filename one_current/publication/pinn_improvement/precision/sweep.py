import experiment as e
from experiment import *
from concurrent.futures import ProcessPoolExecutor

def job(args):
    split,i,k,settings,name=args
    try:
        r=run(split,i,k,settings,HERE/name)
        return [r['D_rel_L2_pct'],r['t_RMSE'],r['c_rmse_clean_mM'],r['fit_s'],r['residual_before_last'],r['iterations'],r['step_last']]
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print('failed',i,k,str(exc),flush=True)
        return [np.nan]*7

def sweep(split,name,settings,workers):
    d=HERE/name
    d.mkdir(exist_ok=True)
    cfg=dict(split=split,settings=settings,workers=workers,field=sha(HERE/'field.py'),experiment=sha(HERE/'experiment.py'))
    (d/'protocol.json').write_text(json.dumps(cfg,indent=2))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k in (1,3):
            N=len(cohort(split)[0])
            rr=[]
            for j,r in enumerate(pool.map(job,[(split,i,k,settings,name) for i in range(N)])):
                if (j+1)%50==0:print(name,k,j+1,flush=True)
                rr.append(r)
            print(name,k,np.nanpercentile(rr,[50,90,100],axis=0),flush=True)
if __name__=='__main__':
    sweep(sys.argv[1],sys.argv[2],json.loads(sys.argv[3]) if len(sys.argv)>3 else {},6)
