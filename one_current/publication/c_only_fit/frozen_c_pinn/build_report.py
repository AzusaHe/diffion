"""Render the frozen-concentration PINN validation study from scored trajectories."""
import base64
from html import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from score import OUT, STAGES, read

START = {"center":"Center", "fno":"FNO"}
STAGE = {"initial":"Start", "Adam":"Adam 500", "L-BFGS":"L-BFGS finish"}
COLORS = {"center":"#ad592c", "fno":"#096963"}
ROWS = ((1,"center"), (1,"fno"), (3,"center"), (3,"fno"))


def curves(groups):
    metrics = (("D_rel_L2_pct","D relative L₂ (%)"),("t_RMSE","t₊ RMSE"),
               ("theta_RMSE","Eight-coefficient RMSE"))
    fig, axes = plt.subplots(2,3, figsize=(12.0,6.9), sharex=True, sharey="col")
    fig.subplots_adjust(left=.10,right=.98,top=.76,bottom=.13,hspace=.19,wspace=.25)
    for row,k in enumerate((1,3)):
        for col,(metric, label) in enumerate(metrics):
            ax = axes[row,col]
            for start in START:
                y = [float(groups[k,start,stage][metric]) for stage in STAGES]
                ax.plot(range(3),y,lw=2.4,marker="o" if start=="fno" else "s",ms=6,
                        ls="-" if start=="fno" else "--",color=COLORS[start],label=START[start])
            if row==0:
                ax.set_title(label,fontsize=12,loc="left",weight="bold",pad=8)
            if col==0:
                ax.set_ylabel("1 current" if k==1 else "3 currents",weight="bold",labelpad=9)
            ax.set_xticks(range(3),["Start","Adam","L-BFGS"])
            ax.set_xlim(-.13,2.13)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y",color="#e2e7e5",lw=.7)
            ax.spines[["top","right"]].set_visible(False)
            ax.tick_params(labelsize=9, length=2)
    fig.text(.04,.942,"Transport recovery with the concentration field fixed",fontsize=21,weight="bold",color="#213831")
    fig.text(.04,.891,"Median of eight material errors at each stage. Lower values indicate closer agreement with synthetic truth.",
             fontsize=11,color="#405851")
    fig.legend(*axes[0,0].get_legend_handles_labels(), ncol=2, loc="upper left",bbox_to_anchor=(.04,.868),frameon=False,fontsize=10)
    fig.text(.04,.041,"Curve errors are restricted to observed concentrations. Coefficient RMSE covers all eight normalized Bernstein controls.",fontsize=10)
    path = OUT / "transport_recovery.png"
    fig.savefig(path,dpi=180,facecolor="white")
    plt.close(fig)
    return path


def heatmap(coeff):
    labels=["D₁","D₂","D₃","D₄","t₁","t₂","t₃","t₄"]
    order=[(k,start,stage) for k,start in ROWS for stage in ("initial","L-BFGS")]
    vals=np.array([[float(coeff[k,start,stage,("D" if j<4 else "t")+str(j%4+1)]["median_normalized_abs_error"])
                    for j in range(8)] for k,start,stage in order])
    fig,ax=plt.subplots(figsize=(11.5,5.95))
    fig.subplots_adjust(left=.24,right=.90,top=.77,bottom=.10)
    img=ax.imshow(vals,aspect="auto",cmap="YlGnBu",vmin=0,vmax=max(.04,vals.max()))
    for i,row in enumerate(vals):
        for j,val in enumerate(row):
            rgba=img.cmap(img.norm(val)); light=sum(c*z for c,z in zip(rgba[:3],(.213,.715,.072)))
            ax.text(j,i,f"{val:.3f}",ha="center",va="center",fontsize=10,color="#172627" if light>.46 else "#fff")
    ax.set_xticks(range(8),labels); ax.tick_params(top=True,labeltop=True,bottom=False,labelbottom=False,length=0,pad=8)
    ax.set_yticks(range(8),[f"{k} {'current' if k==1 else 'currents'}   ·   {START[start]}   ·   {'Start' if stage=='initial' else 'Final'}"
                            for k,start,stage in order],fontsize=9)
    ax.axvline(3.5,color="#fff",lw=2)
    for y in (1.5,3.5,5.5): ax.axhline(y,color="white",lw=2)
    ax.spines[:].set_visible(False)
    cb=fig.colorbar(img,ax=ax,pad=.026,shrink=.86,aspect=19); cb.set_label("Absolute error on [0, 1]",fontsize=10)
    fig.text(.045,.927,"Which transport coefficients moved closer to truth?",fontsize=19,weight="bold",color="#213831")
    fig.text(.045,.871,"Each value is the median absolute error for one normalized coefficient across the eight materials.",fontsize=11,color="#405851")
    path=OUT / "coefficient_errors.png"
    fig.savefig(path,dpi=170,facecolor="white");plt.close(fig)
    return path


def img(path, alt):
    return '<img alt="'+escape(alt)+'" src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">'


def fmt(value,digits=3):
    return f"{float(value):.{digits}g}"


def table(headers,body):
    return "<div class='scroll'><table><thead><tr>"+ "".join(f"<th>{escape(c)}</th>" for c in headers) + "</tr></thead><tbody>" + "".join(
        "<tr>"+"".join(f"<td>{escape(str(c))}</td>" for c in row)+"</tr>" for row in body)+"</tbody></table></div>"


def main():
    summary=read(OUT/"cohort_summary.csv")
    groups={(int(r["currents"]),r["start"],r["stage"]):r for r in summary}
    coeff={(int(r["currents"]),r["start"],r["stage"],r["coefficient"]):r for r in read(OUT/"coefficient_summary.csv")}
    assert len(groups)==12 and len(coeff)==96
    p1,p2=curves(groups),heatmap(coeff)
    case=lambda k,st:f"{k} · {START[st]}"
    accuracy=table(["Currents · start","Stage","D rel. L₂ (%)","t₊ RMSE","t₊ rel. L₂ (%)","θ RMSE","D controls RMSE","t₊ controls RMSE"],
        [[case(k,s),STAGE[t]]+[fmt(groups[k,s,t][m]) for m in ("D_rel_L2_pct","t_RMSE","t_rel_L2_pct","theta_RMSE","theta_D_RMSE","theta_t_RMSE")]
        for k,s in ROWS for t in STAGES])
    wins=table(["Currents · start","Stage","D improved","t₊ improved","Both improved","θ improved"],
        [[case(k,s),STAGE[t]]+[f'{groups[k,s,t][m]}/8' for m in (
            "D_rel_L2_pct_improved_vs_start","t_RMSE_improved_vs_start","both_curves_improved_vs_start","theta_RMSE_improved_vs_start")]
         for k,s in ROWS for t in STAGES[1:]])
    physics=table(["Currents · start","Stage","Salt","Volume","Wall flux","Physics sum","At true θ¹","Fit lower¹","Weighted objective²"],
        [[case(k,s),STAGE[t]]+[fmt(groups[k,s,t][m]) for m in ("pde","vol","bc","physics","truth_physics")]
         +[f'{groups[k,s,t]["physics_lower_than_truth_same_fields"]}/8',fmt(groups[k,s,t]["objective"])] for k,s in ROWS for t in STAGES])
    cost=table(["Currents · start","Stage","Median iterations","Objective calls","Stage wall time (s)","Fit total so far (s)"],
        [[case(k,s),STAGE[t]]+[fmt(groups[k,s,t][m],4) for m in ("iterations","closure_evaluations","stage_seconds","total_seconds")]
         for k,s in ROWS for t in STAGES[1:]])
    c_final=[groups[k,"fno","L-BFGS"] for k in (1,3)]
    fno_both = sum(int(groups[k,"fno","L-BFGS"]["both_curves_improved_vs_start"]) for k in (1,3))
    center_both = sum(int(groups[k,"center","L-BFGS"]["both_curves_improved_vs_start"]) for k in (1,3))
    common_rows=read(OUT/"common_support_summary.csv")
    common = {(r["start"],r["metric"]):r for r in common_rows if r["stage"]=="L-BFGS"}
    fno_common_start=next(r for r in common_rows if (r["start"],r["stage"],r["metric"])==("fno","initial","D_rel_L2_pct"))
    fno_common_final=common["fno","D_rel_L2_pct"]
    common_table=table(["Initialization","Final error on shared range","1 current","3 currents","Materials with lower error at 3 currents"],
        [[START[s],label,fmt(common[s,m]["median_1"]),fmt(common[s,m]["median_3"]),f'{common[s,m]["three_lower"]}/8']
         for s in START for m,label in (("D_rel_L2_pct","D relative L₂ (%)"),("t_RMSE","t₊ RMSE"))])
    theta_wins = {s:sum(int(groups[k,s,"L-BFGS"]["theta_RMSE_improved_vs_start"]) for k in (1,3)) for s in START}
    physics_wins = sum(int(groups[k,s,"L-BFGS"]["physics_lower_than_truth_same_fields"]) for k,s in ROWS)
    objective_wins = sum(int(groups[k,s,"L-BFGS"]["objective_improved_vs_start"]) for k,s in ROWS)
    physics_improved = sum(int(groups[k,s,"L-BFGS"]["physics_improved_vs_start"]) for k,s in ROWS)
    html=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Transport recovery with frozen concentration</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#fafbf9;color:#223a34;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1120px;margin:auto;padding:44px 30px 58px}}h1,h2,h3{{line-height:1.15}}h1{{font-size:clamp(32px,5vw,49px);letter-spacing:-.035em;margin:0 0 17px}}
h2{{font-size:25px;margin:36px 0 11px}}p{{max-width:91ch;margin:8px 0 12px}}figure{{margin:21px 0 11px;background:white;border:1px solid #dce4df}}figure img{{display:block;width:100%;height:auto}}
.lead{{font-size:18px}}.note{{color:#465d54;font-size:14px}}a{{color:#006b64}}table{{width:100%;border-collapse:collapse;min-width:700px;font-size:14px;font-variant-numeric:tabular-nums}}
.scroll{{overflow:auto;margin:14px 0 20px}}td,th{{text-align:right;padding:7px 10px;border-bottom:1px solid #d9e3de}}th{{background:#eaf2ed}}
td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){{text-align:left;white-space:nowrap}}details{{margin:18px 0}}summary{{cursor:pointer;font-weight:650}}
</style></head><body><main><h1>Transport recovery with frozen concentration</h1>
<p class="lead">Eight validation materials, corrected-noisy 290 × 151 observations and one or three applied currents per material. Each inversion learns a velocity field and eight transport coefficients while the fitted concentration network stays fixed. The FNO used separate training materials and its checkpoint was selected on this validation split.</p>
<p>The concentration fields come from the <a href="../lbfgs_continuation/results.html">600-iteration L-BFGS checkpoints</a> following 2,000 Adam updates. Median clean-field RMSE stays at <strong>{fmt(c_final[0]['c_rmse_clean_mM'])} mM</strong> for one current and <strong>{fmt(c_final[1]['c_rmse_clean_mM'])} mM</strong> for three throughout all refinement stages.</p>
<h2>Recovery against known material properties</h2>
<p>After the L-BFGS finish, both transport curves improved over their starting estimates in <strong>{center_both} of 16</strong> center-initialized fits and <strong>{fno_both} of 16</strong> FNO-initialized fits. Each count includes the same eight materials at each of two current counts.</p>
<figure>{img(p1,"Median D, transference and eight-coefficient recovery at initialization, after Adam and after L-BFGS.")}</figure>
<p>Each material is compared with its own synthetic ground truth. The curve scores use 301 equally spaced concentrations inside the observed interval intersected with the 0–6 mol/L model domain. Direct coefficient RMSE applies equal weight to the four diffusivity and four transference controls in [0, 1]. Curve scores depend on the combinations of controls expressed inside the observed interval.</p>
{accuracy}<h3>Materials that improved over their own start</h3>{wins}
<h3>One versus three currents on the same concentration interval</h3>
<p>The single-current observations are contained within the three-current observations. For this comparison, both fitted models are scored on the intersection of their observed concentration intervals for each material. All three-current fits still use their full observations during training.</p>
<p>On this common range, the FNO started with median D errors of {float(fno_common_start['median_1']):.2f}% at one current and {float(fno_common_start['median_3']):.2f}% at three. Frozen-field refinement raised those errors to {float(fno_common_final['median_1']):.2f}% and {float(fno_common_final['median_3']):.2f}%, respectively.</p>
{common_table}
<h2>Individual transport coefficients</h2>
<p>The first four Bernstein controls parameterize log diffusivity and the last four parameterize t₊. Final eight-coefficient RMSE improved over initialization in {theta_wins['center']}/16 center fits and {theta_wins['fno']}/16 FNO fits. With the center start the median t₊-control RMSE remained {fmt(groups[1,'center','L-BFGS']['theta_t_RMSE'])} for one current and {fmt(groups[3,'center','L-BFGS']['theta_t_RMSE'])} for three. <a href="curves.html">Explore individual curves and true and fitted coefficients</a>.</p>
<figure>{img(p2,"Median absolute errors at start and finish for each of the eight normalized transport coefficients.")}</figure>
<h2>Physics consistency and fitting cost</h2>
<p>Each start uses the same corrected-noisy observations and deterministic material-specific velocity initialization. Center initializes all coefficients at 0.5. FNO uses the native corrected-noisy supervised model for the matching number of currents. The eight material coefficients are bounded during the inversion. Synthetic transport labels and paired clean concentration fields are used only to evaluate the fits.</p>
<p>Adam jointly adjusts velocity weights and coefficient logits for 500 updates using 64 random physics points per current per update. A further L-BFGS stage uses a fixed set of 256 collocation points per current for up to 100 iterations. The strong-form physics terms enforce salt conservation, volume conservation and the imposed wall flux. The velocity data target is reconstructed from the measured concentration movie.</p>
{physics}
<p>The final weighted objective improved over initialization in {objective_wins}/32 fits. The independently evaluated physics sum improved in {physics_improved}/32. In {physics_wins}/32 final fits, the inferred coefficients gave a lower physics sum than the true coefficients on the same fitted fields. Errors in concentration derivatives and recovered velocity are plausible contributors. Isolating their effects would require independent derivative and velocity comparisons.</p>
<p class="note">¹ At each stage the independent evaluation uses the same concentration and velocity fields and the same 2,048 fresh Sobol points per current, then substitutes true θ. “Fit lower” counts materials where the stage’s coefficients yield a smaller physics sum. The stage field values are unchanged by the substitution.</p>
<p class="note">² The weighted objective includes concentration and reconstructed velocity observation terms and 100 times each normalized physics term. Each entry in the table is a median across materials. Sums of separate medians can differ from the median of the sum.</p>
<details><summary>Optimizer iterations, evaluations and timing</summary>{cost}<p class="note">Timings cover the inverse updates on one RTX 4090. Preparing the frozen concentration network, training the FNO and evaluating the reported scores are separate costs.</p></details>
<h2>Data and reproducibility</h2>
<p><a href="material_scores.csv">All scores, true and fitted coefficients</a> · <a href="cohort_summary.csv">Cohort results</a> · <a href="coefficient_summary.csv">Coefficient errors</a> · <a href="measurements.csv">Recorded physics objectives</a> · <a href="protocol.json">Training settings</a> · <a href="starts_provenance.json">FNO checkpoint provenance</a> · <a href="transport_recovery.png">Recovery figure</a> · <a href="coefficient_errors.png">Coefficient figure</a></p>
<p><a href="common_support.csv">Per-material shared-interval comparison</a> · <a href="common_support_summary.csv">Shared-interval summaries</a> · <a href="endpoint_audit.json">Independent CPU replay of all 32 final checkpoints</a></p>
</main></body></html>"""
    (OUT/"results.html").write_text(html,encoding="utf-8")


if __name__ == "__main__":
    main()
