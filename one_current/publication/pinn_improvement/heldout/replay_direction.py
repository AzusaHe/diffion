"""Count excursions and errors per replayed trajectory according to applied current."""
import numpy as np
from collect import read,save,METHODS,ID

def compare():
    rows=read('replay.csv')
    out=[]
    for method in (*METHODS,'truth'):
        selected=[r for r in rows if r['method']==method]
        assert list(sorted(int(r['material_id']) for r in selected))==sorted(ID)
        table=[]
        for r in selected:
            for j in (1,2):
                current,err,lo,hi=(float(r[f'unused{j}_{col}']) for col in ('iota','rmse_mM','min_c_nd','max_c_nd'))
                start=float(r['fitted_iota'])
                assert current>0 and start>0 and current!=start
                table.append((current>start,err,lo<0,hi>2))
        for greater in (False,True):
            group=[row for row in table if row[0]==greater]
            out.append(dict(method=method,current_vs_input='higher' if greater else 'lower',n_trajectories=len(group),
                        median_trajectory_rmse_mM=np.median([r[1] for r in group]),
                        negative=sum(r[2] for r in group),above_range=sum(r[3] for r in group),
                        outside=sum(r[2] or r[3] for r in group)))
        assert sum(row['outside'] for row in out[-2:])==sum(int(r['outside_range_currents']) for r in selected)
    save('replay_direction.csv',out)

if __name__=='__main__':
    compare()
