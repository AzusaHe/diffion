"""Additional held-out analyses. No training or parameter selection."""
from collect import ROOT, METHODS, ID, COHORTS, read, save
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
from matplotlib.lines import Line2D


def common(data):
    with np.load(ROOT.parents[2]/'clean_gaussian/corrected_noisy_results/material_index.npz') as z:
        ix=z['split']=='test'
        np.testing.assert_array_equal(z['ids'][ix],ID)
        truth=z['theta'][ix].astype(float)
    out=[]
    for i,mid in enumerate(ID):
        for method in METHODS:
            one,three=[data[k,method,mid] for k in (1,3)]
            lo=max(0,float(one['lo']),float(three['lo']))
            hi=min(2,float(one['hi']),float(three['hi']))
            assert 0<=lo<hi<=2
            assert abs(float(one['span_M'])-3*(hi-lo))<1e-10
            u=np.linspace(lo/2,hi/2,301)
            B=np.column_stack(((1-u)**3,3*u*(1-u)**2,3*u**2*(1-u),u**3))
            def curves(t):
                return 20**(B@t[:4]),1.25*(B@t[4:])-.25
            dc,tc=curves(truth[i])
            norm=np.linalg.norm
            row=dict(test_order=i+1,material_id=mid,method=method,c_low_M=3*lo,c_high_M=3*hi,
                     one_span_M=one['span_M'],three_span_M=three['span_M'])
            for prefix,arm in [('one',one),('three',three)]:
                d,t=curves(np.array([float(arm[f'theta_{j}']) for j in range(8)]))
                row[prefix+'_D_pct']=100*norm(d-dc)/norm(dc)
                row[prefix+'_t_RMSE']=norm(t-tc)/np.sqrt(301)
                row[prefix+'_t_pct']=100*norm(t-tc)/norm(tc)
            np.testing.assert_allclose([row['one_D_pct'],row['one_t_RMSE']],
                                       [float(one['D_rel_L2_pct']),float(one['t_RMSE'])],rtol=1e-8,atol=1e-11)
            out.append(row)
    save('common_range.csv',out)
    summary=[]
    for cohort,idx in COHORTS.items():
        for method in METHODS:
            subset=[r for r in out if r['method']==method][idx]
            for metric in ('D_pct','t_RMSE','t_pct'):
                a,b=[np.array([r[p+'_'+metric] for r in subset]) for p in ('one','three')]
                summary.append(dict(cohort=cohort,n=len(subset),method=method,metric=metric,
                                    one_median=np.median(a),three_median=np.median(b),
                                    median_paired_change=np.median(b-a),wins=int((b<a).sum())))
    save('common_summary.csv',summary)


def plots(data):
    dark='#193847'
    mpl.rcParams.update({"font.size":9.6,"font.family":"DejaVu Sans","axes.labelcolor":dark,
                         "xtick.color":dark,"ytick.color":dark,"text.color":dark,
                         "axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.spines.bottom":False,"axes.axisbelow":True})
    # Each point is a quantile. The end points and all numeric summaries remain available in the CSVs.
    arms=['baseline','balance_joint','fno_diffusion','balance_diffusion']
    style=[('Standard PINN','#4d647d','-'),('Integral start only','#c66a20','--'),
           ('Diffusion profile only','#8053a1',':'),('Integral start + profile','#006b64','-')]
    fig,axs=plt.subplots(2,3,figsize=(8.4,4.96))
    metrics=[('D_rel_L2_pct',r'$D$ relative error (%)'),('t_RMSE',r'$t_+$ RMSE'),
             ('c_rmse_clean_mM','Field RMSE (mM)')]
    for i,k in enumerate((1,3)):
        for j,(key,title) in enumerate(metrics):
            ax=axs[i,j]
            if i==0:ax.set_title(title,fontsize=11,pad=9)
            for method,(label,color,ls) in zip(arms,style):
                vals=np.sort([float(data[k,method,mid][key]) for mid in ID])
                assert np.all(vals>0) and len(vals)==389
                ax.step(vals,100*np.arange(1,len(ID)+1)/len(ID),lw=1.85 if method=='balance_diffusion' else 1.55,
                        ls=ls,color=color,where='post',label=label)
            ax.set_ylim(-1,103);ax.set_yticks([0,25,50,75,100])
            if j==0:
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
                ax.set_ylabel('1 current' if k==1 else '3 currents',fontsize=10.6,labelpad=6,weight='bold')
            else:ax.tick_params(labelleft=False)
            ax.tick_params(axis='both',which='both',length=0,pad=3)
            ax.set_xscale('log')
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
            ax.grid(axis='both',which='major',lw=.65,color='#d7e2e6')
            ax.axhline(50,lw=.7,color='#7d939d',ls='--',zorder=0)
            ax.set_facecolor('#fcfdfd')
    for j,(_key,title) in enumerate(metrics):
        lo=min(ax.get_xlim()[0] for ax in axs[:,j])
        hi=max(ax.get_xlim()[1] for ax in axs[:,j])
        for ax in axs[:,j]:
            ax.set_xlim(lo,hi)
            step=1 if hi/lo>160 else .5
            ticks=[10**ex*f for ex in range(-5,5) for f in ([1] if step==1 else [1,3])
                   if lo<=10**ex*f<=hi]
            if len(ticks)<3:
                ticks=[10**ex*f for ex in range(-5,5) for f in [1,3] if lo<=10**ex*f<=hi]
            ax.set_xticks(ticks)
            ax.set_xticklabels([f'{x:g}' for x in ticks],fontsize=9.25)
    lines=[Line2D([],[],color=c,ls=l,lw=2.1,label=n) for n,c,l in style]
    fig.legend(handles=lines,ncol=2,loc='lower center',frameon=False,columnspacing=2.6,fontsize=10.0,
               borderaxespad=.1,handlelength=2.7)
    fig.subplots_adjust(left=.115,right=.981,bottom=.196,top=.911,hspace=.24,wspace=.105)
    fig.savefig(ROOT/'test_distributions.png',dpi=300,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    inputs=read('per_material.csv')
    lookup={(int(r['currents']),r['method'],int(r['material_id'])):r for r in inputs}
    assert len(inputs)==len(lookup)==389*2*len(METHODS)
    common(lookup)
    plots(lookup)
