"""Render the paired zero-penalty start comparison without loading raw observations."""
from pathlib import Path
import csv
import json

import numpy as np
from start_intervals import intervals, figure, save_intervals

OUT = Path(__file__).resolve().parent / 'start_comparison'
with (OUT/'per_material.csv').open(newline='',encoding='utf8') as f:
    records = list(csv.DictReader(f))
protocol = json.loads((OUT/'protocol.json').read_text())
assert protocol['settings']['ridge']==0 and protocol['settings']['iters']==20
assert max(protocol['replay_max_abs_diff'].values())==0
assert len(records)==778 and len({r['material_id'] for r in records})==389
for i,(a,b) in enumerate(zip(records[::2],records[1::2])):
    assert a['start']=='center' and b['start']=='fno'
    assert a['order_in_split']==str(i+1) and int(a['benchmark300'])==int(i<300)
    assert all(a[k]==b[k] for k in ('material_id','current_index','order_in_split','valid_frames',
                                   'lo','hi','noisy_sha256','benchmark300'))
    assert all(float(a[f'start_{q}'])==.5 for q in range(8))
    assert a['converged']==b['converged']=='True'


def paired_plot(x,y,metric):
    """One dot per material, common scales within each panel."""
    if metric=='steps':
        # Repeated integer pairs are encoded by area.
        points,counts=np.unique(np.c_[x,y],axis=0,return_counts=True)
        sizes=np.sqrt(counts)*1.15+1.8
        ticks=range(0,21,5)
        pos=lambda a: a/20
        label='Gauss–Newton steps'
    else:
        points=np.c_[x,y]
        sizes=np.full(len(x),2.45)
        bound=max(250, 50*int(np.ceil(points.max()/50)))
        ticks=range(0,bound+1,50*max(1,bound//250))
        pos=lambda a: a/bound
        label='Fit time (ms)'
    assert min(pos(np.min(points)),1)>=0 and pos(np.max(points))<=1
    svg=['<svg viewBox="0 0 345 320" role="img" aria-label="'+label+' per material, FNO versus center">']
    for tick in ticks:
        xx,yy=54+254*pos(tick),268-254*pos(tick)
        svg.append(f'<path d="M54 {yy}H308 M{xx} 14V268" stroke="#dfE7ec"/>'
                   f'<text x="{xx}" y="286">{tick}</text><text x="35" y="{yy+4}">{tick}</text>')
    svg.append('<path d="M54 268L308 14" stroke="#647382" stroke-dasharray="5 4"/>')
    for (a,b),radius in zip(points,sizes):
        fill='#116c60' if a>b else '#af4e21' if a<b else '#6c7b8a'
        svg.append(f'<circle cx="{54+254*pos(a):.2f}" cy="{268-254*pos(b):.2f}" r="{radius:.2f}" fill="{fill}" opacity=".71"/>')
    svg.append(f'<text x="181" y="311">Center · {label}</text><text transform="translate(12,141) rotate(-90)">FNO · {label}</text></svg>')
    return ''.join(svg)


def cohort(n, interval_rows):
    def get(key):
        return np.array([float(r[key]) for r in records[:2*n]]).reshape(n,2)
    def med(key): return np.median(get(key),axis=0)
    d,t=get('D_rel_L2_pct'),get('t_RMSE')
    steps,ms=get('iterations'),get('fit_s')*1000
    gap=ms[:,0]-ms[:,1]
    stats=intervals(n,get)
    interval_rows.extend(stats.values())
    timing=stats["fit_s", "center_minus_fno"]
    low,high=timing["ci95_low"],timing["ci95_high"]
    plot=figure(OUT,n,stats)
    maxcoef=max(abs(np.diff(get(f'theta_{j}'),axis=1)).max() for j in range(8))
    assert maxcoef<5e-7
    nsteps=steps[:,0]-steps[:,1]
    rowlist=[]
    def row(label,vals,fmt,unit=''):
        rowlist.append('<tr><th>'+label+'</th>'+''.join(f'<td>{v:{fmt}}{unit}</td>' for v in vals)+'</tr>')
    row('Initial 𝒟 error',med('initial_D_rel_L2_pct'),'.3f','%')
    row('Initial t₊⁰ RMSE',med('initial_t_RMSE'),'.5f')
    row('Final 𝒟 error',med('D_rel_L2_pct'),'.6f','%')
    row('Final t₊⁰ RMSE',med('t_RMSE'),'.8f')
    row('Final t₊⁰ relative L₂',med('t_rel_L2_pct'),'.5f','%')
    row('Clean field RMSE',med('c_rmse_clean_mM'),'.5f',' mM')
    row('Clean wall RMSE',med('c_rmse_wall_clean_mM'),'.5f',' mM')
    row('Gauss–Newton steps',np.median(steps,0),'.0f')
    row('Fit time',np.median(ms,0),'.2f',' ms')
    row('Converged',[n,n],'d',f' / {n}')
    return f"""<section class="s{n}">
    <h2>The two starts produced nearly identical final errors</h2>
    <p>Every fit converged. On {n} paired materials the largest absolute change in any of the eight
    normalized coefficients was {maxcoef:.2g}. The largest differences in 𝒟 error and t₊⁰ RMSE were
    {abs(d[:,0]-d[:,1]).max():.3g} percentage points and {abs(t[:,0]-t[:,1]).max():.3g}, respectively.</p>
    <figure><img src="data:image/png;base64,{plot}" alt="Center and FNO start on {n} materials. The final errors agree to the displayed precision. Median fit times are {np.median(ms[:,0]):.2f} and {np.median(ms[:,1]):.2f} ms.">
    <figcaption class="sm">Thick bars show 95% confidence intervals for the medians. Thin capped bars show the
    middle 80% of materials. Each of the 5,000 bootstrap samples keeps the two starts for a material together.
    These intervals reflect variation across materials in this experiment. Each fit was timed once.</figcaption></figure>
    <table><thead><tr><th>Median across {n} materials</th><th>Center</th><th>FNO</th></tr></thead>
    <tbody>{''.join(rowlist)}</tbody></table>
    <h2>FNO reduced the number of iterations</h2>
    <p>FNO took fewer steps on {sum(nsteps>0)} materials, the same number on {sum(nsteps==0)} and more on
    {sum(nsteps<0)}. The FNO start was faster on {sum(gap>0)} of {n} materials. The median time saved per pair was
    <b>{timing['median']:.2f} ms</b> (95% bootstrap interval {low:.2f}–{high:.2f} ms).</p>
    <div class="plots">{paired_plot(*steps.T,'steps')}{paired_plot(*ms.T,'ms')}</div>
    <p class="sm"><b class="green">Below the diagonal</b> favors the FNO start.
    <b class="rust">Above it</b> favors the center. Larger circles on the step plot indicate more materials.
    Each time point represents one material. The table takes the median for each start separately.
    Paired savings use the median of within-material differences, with 5,000 material resamples.</p></section>"""


html="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hybrid inversion | Center and FNO initialization</title>
<style>
body{max-width:850px;margin:auto;padding:28px 5vw 50px;background:#fbfcfd;color:#152e41;font:16px/1.55 system-ui,sans-serif}
h1{font:700 clamp(29px,5vw,43px)/1.12 Georgia,serif;letter-spacing:-.02em;margin:12px 0}
h2{font-size:21px;line-height:1.3;margin:30px 0 10px}
p{margin:10px 0 19px}small,.green,b{color:#116c60}.rust{color:#af4e21}
small{font-weight:700;letter-spacing:.12em}
input{position:absolute;opacity:0}label{display:inline-block;padding:9px 13px;cursor:pointer;color:#274559;background:#e6eef3;border-radius:6px;font-weight:600;font-size:14px;margin:3px 5px 0 0}
input:checked+label{background:#104a51;color:#fff}input:focus-visible+label{outline:3px solid #df8544}
#main:checked~.s389,#full:checked~.s300{display:none}
table{width:100%;border-collapse:collapse;background:white;font-size:clamp(12px,2.3vw,15px);font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:8px 1.5%;border-bottom:1px solid #dbe4ea}
th:first-child{text-align:left}tbody th{font-weight:450}
thead th{background:#173e54;color:white}tbody tr:nth-child(3),tbody tr:nth-child(4){background:#e0f3ec}
.plots{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(305px,100%),1fr));gap:12px}
figure{margin:1.25rem 0;break-inside:avoid}figure img{display:block;width:100%;height:auto}
figcaption{margin-top:.6rem} @media(max-width:640px){figure{overflow-x:auto}figure img{min-width:670px}}
svg{width:100%;background:white}text{font:12px system-ui,sans-serif;text-anchor:middle;fill:#345}
.sm,footer{font-size:14px;color:#486072}footer{border-top:1px solid #bdd1dc;margin-top:23px;padding-top:13px}
</style><body>
<small>ZERO-PENALTY HYBRID · ONE CURRENT PER MATERIAL</small>
<h1>Does the hybrid need an FNO start?</h1>
<p>The center sets all eight transport coefficients to 0.5. The FNO supplies material-specific coefficients.
Both initialize the field from the same corrected Gaussian observations at 290 × 151.</p>
<input type="radio" name="n" id="main" checked><label for="main">Matched 300</label>
<input type="radio" name="n" id="full"><label for="full">All 389 test materials</label>"""
interval_rows=[]
html+=cohort(300,interval_rows)+cohort(389,interval_rows)
save_intervals(OUT,interval_rows)
html+="""<footer>The 389 test materials include the matched 300. Each fit uses 26 spatial features,
a 20-step cap and zero penalty on departing from the starting coefficients. The field and coefficients
are updated together. Both properties are scored on 301 points over each material’s observed concentration
range within the model domain. 𝒟 uses relative L₂ error. Field and wall RMSE compare with the clean
reference. The wall region covers 29 bins at each end.
<p>Six CPU workers used one BLAS thread each. The first start alternated between materials.
Times cover the hybrid fit only. FNO weights were frozen and its predictions cached.
The original FNO required 201.2 s to train and averaged 0.436 ms per material for batched inference.
The repeated FNO fits reproduced the archived coefficients exactly.</p></footer></body></html>"""
(OUT/'comparison.html').write_text(html,encoding='utf8')
print('Checked 389 pairs and wrote',OUT/'comparison.html')
