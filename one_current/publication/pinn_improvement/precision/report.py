"""Make one portable HTML result page with the matched and full-split results."""
import base64
from display import *
from html import escape
from collections import Counter

def table(headers,body):
    head=''.join('<th>'+escape(label)+'</th>' for label in headers)
    rr=[]
    for r in body:
        row=''.join('<td>'+escape(str(v))+'</td>' for v in r)
        klass=' class="focus"' if r[0]==labels['tanh'] else ''
        rr.append(f'<tr{klass}>'+row+'</tr>')
    return '<div class="scroll"><table><thead><tr>'+head+'</tr></thead><tbody>'+''.join(rr)+'</tbody></table></div>'

def overview(n):
    rr=[]
    for k in (1,3):
        for m in methods:
            if n==389 and m=='jax':continue
            def show(q,digits=3,stat='median'):
                num=val(n,k,m,q,stat)
                return f'{num:.{digits}f}' if num is not None else '—'
            rr.append([labels[m],k,show(D),show(T,5),show('t_rel_L2_pct',2),show(D,3,'p90'),show(T,5,'p90'),
                       show(C,4),show(W,4),show('fit_s')])
    return table(['Method','Currents','D (%)','t₊ RMSE','t₊ (%)','D P90 (%)','t₊ RMSE P90','Field (mM)','Walls (mM)','Fit (s)'],rr)
def gap():
    rr=[]
    for r in rows(HERE/'paired.csv'):
        if r['reference']!='jax' or r['metric'] not in (D,T):continue
        d=r['metric']==D
        fmt=lambda key: f"{float(r[key]):+.5f}" if d else f"{float(r[key]):+.7f}"
        rr.append([('D (percentage points)' if d else 't₊ RMSE'),r['currents'],r['tanh_lower']+' / 300',fmt('difference_of_medians'),
                   fmt('diff_median_lo')+' to '+fmt('diff_median_hi')])
        assert float(r['diff_median_lo'])<0<float(r['diff_median_hi'])
    return table(['Metric','Currents','Hybrid lower','Median gap','95% interval'],rr)
def common():
    d=rows(HERE/'replay_check.csv')
    assert len(d)==1800
    result=[]
    for m,name in [('truth','Generating coefficients'),('jax','JAX L-BFGS-B'),('tanh',labels['tanh'])]:
        row=[name]
        for k in (1,3):
            data=[float(r['c_rmse_clean_mM']) for r in d if r['method']==m and int(r['currents'])==k]
            assert len(data)==300
            row.extend([f'{v:.4f}' for v in np.percentile(data,[50,90])])
        result.append(row)
    return table(['Coefficient source','1 current','1 current P90','3 currents','3 currents P90'],result)
def image(name,alt):
    uri=base64.b64encode((HERE/(name+'.png')).read_bytes()).decode()
    return f'<figure><img alt="{alt}" src="data:image/png;base64,{uri}"></figure>'
def make():
    p="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Transport recovery | Conservative hybrid PINN</title>
<style>
*{box-sizing:border-box}body{font:17px/1.55 system-ui,Arial,sans-serif;margin:auto;max-width:1250px;padding:32px clamp(12px,3vw,34px) 60px;color:#173547;background:white}
h1,h2,h3{line-height:1.15;letter-spacing:-.02em}h1{font-size:clamp(32px,4.6vw,52px);margin:15px 0}h2{font-size:28px;margin-top:1.3em}
h3{font-size:20px}p,li{max-width:91ch}li{margin-bottom:12px}h1+p{font-size:20px}header{border-top:6px solid #008071;padding-top:16px}
header b,a,.focus{color:#006c60}nav{display:flex;gap:8px 25px;flex-wrap:wrap;border-block:1px solid #ccdbe3;padding:12px 0;font-weight:600;font-size:15px}
figure{margin:18px 0 10px;overflow:auto}figure img{width:100%;min-width:830px;display:block}section{padding-top:4px}section+section{border-top:1px solid #ccdbe3;margin-top:26px}
.scroll{overflow:auto}table{border-collapse:collapse;font-size:14px;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #dce6ec;padding:9px 7px}td:first-child,th:first-child{text-align:left}
th{background:#19394d;color:white}.focus{font-weight:700;background:#e5f6f1}tr:hover{background:#eef4f7}
aside{padding:15px 20px;border-left:4px solid #007e74;background:#f0f7f6;margin:20px 0}small,.note{font-size:15px;color:#465f71}
.eq{font:19px/1.6 Georgia,serif;overflow:auto;padding:10px 20px;background:#f4f8fa;margin:14px 0}
@media print{body{font-size:12px;padding:0}nav{display:none}figure img{min-width:0}table{font-size:9px}td,th{padding:4px}
figure,.scroll,aside{break-inside:avoid}h2,h3{break-after:avoid}} </style>
<header><b>DIFFION &nbsp; / &nbsp; INVERSE TRANSPORT &nbsp; / &nbsp; CORRECTED GAUSSIAN NOISE</b>
<h1>Can a PINN reach JAX accuracy?</h1>
<p>On 300 matched test materials, the conservative hybrid reached nearly the same median errors as JAX L-BFGS-B. Its measured median fit took 53 ms with one current and 150 ms with three.</p>
<aside><b>Which variant appears in the paper?</b> This study highlights the penalized hybrid. The paper reports the zero-penalty variant labeled <code>no_prior</code> in the scores. On the same 300 one-current cases its median diffusivity error was 0.318%, its transference-number RMSE was 0.00198 and its median fit took 55.5 ms.</aside></header>
<nav><a href="#cost">Error and cost</a><a href="#paired">Matched comparison</a><a href="#full">All 389 materials</a><a href="#field">Forward check</a><a href="#how">Method and limits</a></nav>
<section id="cost"><h2>What changed the result?</h2>
<p>The earlier PINN used two coordinate networks and balanced data, boundary and PDE losses. The new model learns a spatial field at discrete times, conserves total salt by construction and solves for the field and eight material coefficients together. It uses a different architecture and optimizer.</p>"""
    p+=image('accuracy_cost','Median parameter errors and time per fit for seven methods and two current counts.')
    p+="""<aside><b>The linear control is the key comparison.</b> Removing the tanh activation changes the median D error by less than 0.002 percentage points for either current count. The evidence favors conservation and the joint constrained solve as a package. It provides little evidence that the neural activation adds accuracy.</aside>
<p>The FNO penalty helps most with one current. Removing it changes median D error from 0.285% to 0.318% and t₊ RMSE from 0.00177 to 0.00198. The weighted integral fit gives a fast property estimate, but its errors grow more on difficult materials.</p>
<p class="note">Time is the median wall time per material in the recorded runs. All methods start with the same cached seed-0 FNO. Fits exclude inference, file access, scoring and JIT compilation. The three new collocation fits used six CPU processes with one BLAS thread per process. The weighted integral fit used one CPU worker. JAX ran earlier with concurrent CPU workers. Different worker loads and implementations preclude interpreting the timing ratio as a controlled speedup.</p></section>
<section id="paired"><h2>Where do the methods disagree?</h2>"""
    p+=image('paired_errors','JAX versus hybrid per-material errors with equal-error reference lines.')
    p+=gap()
    p+="""<p class="note">The gap is the hybrid median minus the JAX median. A paired bootstrap resampled the same 300 material IDs 5,000 times for each current count. All four 95% intervals include zero. These results support similar typical errors. They do not establish superiority or formal equivalence.</p>
<h3>Matched test results</h3><p>Each input has its own measured concentration interval, clipped to 0–6 mol/L. Scores compare the recovered D and t₊ curves with the reference at 301 uniformly spaced points. The percentage columns give relative L₂ errors. P90 is the 90th percentile. Other columns give medians. Each material has equal weight.</p>"""
    p+=overview(300)
    p+="""<p class="note">The FNO row gives the cached start. A dash indicates a measurement that does not apply or was unavailable. The previous combined PINN used integral initialization and a diffusion profile. The linear control removes the tanh activation. The unpenalized hybrid keeps the FNO start. All 600 archived JAX results are included, with one abnormal termination at one current and four time limits at three.</p></section>
<section id="full"><h2>All 389 held-out materials</h2>
<p>All 778 primary fits met the stopping criteria. The hybrid lowered both property errors relative to the previous combined PINN on 383 of 389 one-current cases and 388 of 389 three-current cases. JAX references cover the first 300 materials only.</p>"""
    p+=overview(389)
    p+="""<p class="note">Field RMSE compares fitted native bin averages with clean synthetic concentrations over valid frames. Wall RMSE uses the outermost 29 bins on each side. Clean 1,160-cell fields were averaged by fours only for evaluation. No supplied noisy grid was downsampled. The three-current inputs include the selected single current. Changes in observed concentration span also affect the errors.</p></section>
<section id="field"><h2>Independent concentration check</h2>
<p>To compare the inferred properties through the same numerical model, we replayed each set of coefficients on the measured currents with an independent 580-cell midpoint solver. The table reports clean-field RMSE in mM on the 300 matched materials. The first row measures numerical error even with the generating coefficients.</p>"""
    p+=common()
    p+="""<p>The two fitted methods have almost identical median replay errors. The solver’s own error with true coefficients is much larger than the difference. This check reuses the input currents. It does not measure extrapolation to unseen currents or the native JAX solution. The replay recorded four out-of-range trajectories for JAX estimates on two materials at three currents and none for the hybrid.</p></section>
<section id="how"><h2>How the hybrid works</h2>
<ol><li><b>Fit conserved inventory.</b> For each current and time node, predict cumulative excess salt M. Multiplying by x(1−x) makes M zero at both boundaries. With c = 1 + ∂M/∂x this fixes the mean concentration at one. Set M = 0 at time zero. Bin averages are exact differences of M at the supplied bin faces.</li>
<li><b>Resolve the spatial profile.</b> The 26 fixed features are cos(j arccos(2x−1)) for j = 0,…,25. Each time node and current has its own trainable vector w. A scaled tanh acts on the weighted sum. The method interpolates in space and represents time on a discrete grid.</li></ol>
<div class="eq">M(x, τ) = x(1−x) · 1.5 tanh(w<sub>τ</sub> · φ(x) / 1.5)</div>
<ol start="3"><li><b>Eliminate solvent velocity.</b> Set s(c) = ρ(c) − 861.27c and B = s − cs′. Integration of the solvent balance gives sv = −s′M<sub>τ</sub> + ∫₀ˣ s″c<sub>x</sub>M<sub>τ</sub> dξ. Total salt flux is ι − M<sub>τ</sub>. The resulting nondimensional residual is constrained to zero at the interior nodes.</li></ol>
<div class="eq">R = M<sub>τ</sub> − d(c)c<sub>x</sub> − ι (1−t₊)s/B + (c/B) ∫₀ˣ s″c<sub>x</sub>M<sub>τ</sub> dξ</div>
<ol start="4"><li><b>Solve jointly.</b> Start the field from a least-squares projection of the observations and the eight coefficients from the FNO. At each iteration, linearize the constraints and eliminate the field corrections. Solve the remaining bounded least-squares problem for the eight coefficients and update both together. Minimize the sum of squared dimensionless bin errors plus 0.003² times the squared coefficient distance to the FNO. The linear control replaces the scaled tanh with the identity.</li>
<li><b>Resolve the initial transient.</b> The first observation interval contains 32 substeps concentrated near time zero. The count tapers to one later. A backward difference of order up to four approximates time derivatives. Each field uses 26 interior Chebyshev points. The 290-bin observation loss always uses every valid measurement.</li></ol>
<p>All calculations use float64. The iteration cap was 20. The stop requires a maximum pre-update residual below 10⁻⁷ and a maximum coefficient change below 10⁻⁶. The median fit needed six updates with one current and five with three. These updates solve linear systems and are distinct from Adam epochs. Saved final states passed a second residual check.</p>
<h3>Validation and limits</h3>
<p>The first eight validation materials gave median D errors of 0.250% and 0.121% at one and three currents. The full 156-material validation split includes those eight. A denser 32-feature version with at least two time substeps per interval gave similar errors at higher cost. We fixed 26 features and increased the cap from 10 to 20 to allow slower fits to converge before testing.</p>
<p>The largest final discrete residual across the 778 main fits was below 6 × 10⁻¹². This measures the equations at the chosen nodes. An independent flux check away from the nodes on validation material 31 found a peak discrepancy of about 0.50% of the applied current. The law can therefore be less accurate near a wall than the discrete residual suggests.</p>
<p>These synthetic tests use a known cubic material family, density law, current, uniform starting state and a single corrected noise realization. The method is a hybrid of a discrete-time neural field and numerical collocation. Its results do not establish the same performance for a generic coordinate MLP, another noise distribution or experimental data.</p></section></html>"""
    (HERE/'results.html').write_text(p,encoding='utf-8')
if __name__=='__main__':make()
