"""Regenerate static figures from verified scores, without model calls."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FixedLocator, NullLocator

root=Path(__file__).resolve().parent
report=root.parents[1]
bench=report.parent/'clean_gaussian'
out=root/'plots'
out.mkdir(exist_ok=True)
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
agg={(r['cohort'],int(r['currents']),r['method']):r for r in read(root/'aggregate.csv')}
materials=read(root/'per_material.csv')
assert len(materials)==4668
order=['fno','weak','baseline','balance_joint','fno_diffusion','balance_diffusion']
names=['FNO prediction','Integral fit alone','Standard PINN','PINN + integral start','PINN + diffusion profile','PINN + both changes']
cols=['D_rel_L2_pct','t_RMSE','c_rmse_clean_mM','total_s']
for (scope,k,a),r in agg.items():
    per=[q for q in materials if q['method']==a and int(q['currents'])==k and
         (scope=='all389' or int(q['benchmark300'])==int(scope=='benchmark300'))]
    assert len(set(x['material_id'] for x in per))==len(per)==int(r['n'])
    for key in cols:
        if not r['median_'+key]:continue
        vals=[float(x[key]) for x in per]
        np.testing.assert_allclose([np.mean(vals),np.median(vals)],
          [float(r['mean_'+key]),float(r['median_'+key])],rtol=1.e-9)
def med(scope,k,a,key):
    v=agg[scope,k,a]['median_'+key]
    return float(v) if v else None
dark='#152F41'; muted='#486174';light='#DAE4EB'; blue='#3F62AC';teal='#00796E'; coral='#C45129'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelcolor':dark,
    'xtick.color':muted,'ytick.color':muted,'text.color':dark,'axes.titlecolor':dark,
    'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.bottom':False,'axes.spines.left':False,'axes.axisbelow':True})
def label(fig,x,y,txt,size=11,color=dark,weight='normal',**kw):
    return fig.text(x,y,txt,fontsize=size,color=color,fontweight=weight,va='center',**kw)
def save(fig,name,pdf):
    fig.savefig(out/(name+'.png'),dpi=158,facecolor='white')
    pdf.savefig(fig,facecolor='white')
    plt.close(fig)
def main_comparison():
    fig=plt.figure(figsize=(14.6,7.45))
    label(fig,.026,.942,'Transport recovery and computation time',23,weight='bold')
    label(fig,.026,.883,'Corrected-noisy inputs   ·   290 × 151 grid   ·   500 Adam updates per PINN   ·   Lower is better',12.5,muted)
    for x,col,lab in [(.766,blue,'1 current'),(.868,teal,'3 currents')]:
        fig.add_artist(Rectangle((x,.912),.016,.021,transform=fig.transFigure,facecolor=col))
        label(fig,x+.022,.923,lab,12,weight='bold')
    for x1,x2,txt,col in [(.227,.787,'MEDIAN ERROR   /   389 TEST MATERIALS',muted),(.81,.976,'MEDIAN TIME   /   89 MATERIALS',muted)]:
        label(fig,x1,.798,txt,10,col,'bold')
        fig.add_artist(Line2D([x1,x2],[.77,.77],transform=fig.transFigure,color=light,lw=1.55))
    label(fig,.026,.719,'Method',12.5,weight='bold')
    bottoms=.186;height=.496
    labels=[r'$D$ relative $L_2$ (%)',r'$t_+$ RMSE','Field RMSE (mM)','Time per fit (s)']
    xx=[.227,.419,.611,.81]
    limits=[16.3,.100,153,4.37]
    ticks=[[0,5,10,15],[0,.04,.08],[0,50,100,150],[0,1,2,3,4]]
    for j,key in enumerate(cols):
        ax=fig.add_axes([xx[j],bottoms,.177,height])
        label(fig,xx[j],.719,labels[j],12.5,weight='bold')
        ax.set_ylim(-.5,5.5);ax.set_xlim(0,limits[j]);ax.set_yticks([])
        ax.set_xticks(ticks[j],[(f'{v:g}') for v in ticks[j]])
        ax.tick_params(length=0,pad=6,labelsize=10.6)
        ax.grid(axis='x',color='#E1E9EE',lw=.8)
        for idx,(a,nm) in enumerate(zip(order,names)):
            y=5-idx
            if j==0:
                label(fig,.026,bottoms+(y+.5)*height/6,nm,12.6,teal if idx==5 else dark,
                      'bold' if idx in (2,5) else 'normal')
            if (j==2 and idx<2) or (j==3 and idx==0):
                ax.text(limits[j]*.035,y,'No field fit' if j==2 else 'Cached start',color=muted,fontsize=10.7,va='center',fontstyle='italic')
                continue
            for k,dy,color in [(1,.176,blue),(3,-.176,teal)]:
                value=med('all389' if j!=3 else 'additional89',k,a,key)
                ax.barh(y+dy,value,height=.268,color=color,zorder=2)
                vtext=f'{value:.4f}' if j==1 else (f'{value*1000:.1f} ms' if j==3 and value<.1 else f'{value:.2f}')
                ax.text(value+limits[j]*.023,y+dy,vtext,va='center',fontsize=10.9,weight='bold' if idx==5 else 'normal',
                        bbox=dict(boxstyle='square,pad=.035',fc='white',ec='none'))
    for y in [bottoms+height*4/6,bottoms-.064]:
        fig.add_artist(Line2D([.026,.976],[y,y],transform=fig.transFigure,color=light,lw=1.05))
    label(fig,.026,.080,'Errors use each input’s observed concentration range. Field RMSE compares the fitted concentration with the clean simulation.',11,muted)
    label(fig,.026,.039,'Times use the same 89 materials run together on an RTX 4090. They include integral fitting where used and exclude cached FNO inference.',11,muted)
    return fig

def trade_data():
    sets=read(report/'tables/synthetic_accuracy_cost_300.csv')
    data=[]
    for k in (1,3):
        info=json.loads((bench/f'corrected_noisy_results/grid290/seed0/gaussian_noisy__{k}__fno.json').read_text())
        inference=info['test_s']/info['n_test']
        def add(method,time,d,t,scope):
            data.append(dict(method=method,currents=k,n_error=300,mean_s=float(time),D_pct=float(d),t_RMSE=float(t),timing=scope))
        for a in order:
            r=agg['benchmark300',k,a]
            add(a,float(r['mean_total_s'])+inference,r['median_D_rel_L2_pct'],r['median_t_RMSE'],
                'FNO batch inference over 389' + (' + mean optimization over 300' if a!='fno' else ''))
        for a,name in [('ttt','FNO + TTT'),('nm','Nelder–Mead'),('jax','Local JAX L-BFGS-B')]:
            rows=[r for r in sets if r['test_domain']=='gaussian_noisy' and int(r['currents'])==k and r['grid_x_t']=='290x151' and r['method']==name and (a=='ttt' or r['start']=='FNO')]
            assert len(rows)==1
            r=rows[0]
            assert int(r['n_materials'])==300
            add(a,float(r['time_s_per_material'])+(inference if a=='ttt' else 0),r['D_relative_L2_pct'],r['t_plus_RMSE'],
                'FNO batch inference over 389 + batched TTT over 389' if a=='ttt' else r['timing_scope'])
    with (out/'benchmark300_time_error.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
    return {(r['method'],r['currents']):r for r in data}


def trade_plot(data):
    fig=plt.figure(figsize=(14.6,7.9))
    label(fig,.025,.942,'Computation time versus property error',23,weight='bold')
    label(fig,.025,.882,'300 matched test materials   ·   Corrected noise   ·   290 × 151 grid   ·   Lower left is better',12.5,muted)
    for xp,marker,txt in [(.753,'o','1 current'),(.856,'D','3 currents')]:
        fig.add_artist(Line2D([xp],[.922],transform=fig.transFigure,ls='none',marker=marker,ms=9,mfc=dark,mec='white'))
        label(fig,xp+.012,.922,txt,12,weight='bold')
    # Label offsets in points from the geometric midpoint of the two measured conditions.
    # The two PINN ablations are separately shown in the matched comparison.
    styles=[
        ('fno','FNO','#375B9D',(3,24),(3,23)),
        ('weak','Integral fit','#00776A',(0,-24),(0,-24)),
        ('ttt','FNO + TTT','#8464A9',(-6,17),(-6,17)),
        ('baseline','Standard PINN','#526076',(30,25),(32,25)),
        ('balance_diffusion','Combined PINN','#C54820',(78,0),(78,1)),
        ('nm','Nelder–Mead','#946327',(25,-30),(20,-31)),
        ('jax','JAX L-BFGS-B','#006B90',(-10,27),(-10,27))]
    for j,(field,title,ylim,yt) in enumerate([('D_pct',r'Diffusivity   /   $D$ relative $L_2$ error (%)',(.096,125),[.1,.3,1,3,10,30,100]),
                                             ('t_RMSE',r'Transference number   /   $t_+$ RMSE',(.00082,.35),[.001,.003,.01,.03,.1,.3])]):
        x0=.072+j*.495
        ax=fig.add_axes([x0,.231,.406,.532])
        label(fig,x0,.803,title,14,weight='bold')
        ax.set_xscale('log');ax.set_yscale('log');ax.set_xlim(.00019,630);ax.set_ylim(*ylim)
        ax.set_xticks([.001,.01,.1,1,10,100],['1 ms','10 ms','100 ms','1 s','10 s','100 s'])
        ax.set_yticks(yt,[f'{x:g}' for x in yt])
        ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(length=0,labelsize=11,pad=7)
        ax.grid(color='#DBE5EB',lw=.9)
        ax.set_xlabel('Mean time per material',labelpad=9,fontsize=12.2)
        for method,name,color,off_d,off_t in styles:
            pts=np.array([[data[method,k]['mean_s'],data[method,k][field]] for k in (1,3)])
            ax.plot(*pts.T,lw=1.75,color=color,alpha=.66,zorder=2)
            for (x,y),marker,ms in zip(pts,['o','D'],[9.5,8.2]):
                ax.plot(x,y,marker=marker,mec='white',mew=1.25,color=color,ms=ms,zorder=4)
            off=off_d if j==0 else off_t
            ax.annotate(name,xy=tuple(np.sqrt(pts[0]*pts[1])),xytext=off,
                        xycoords='data',textcoords='offset points',ha='center',va='center',
                        fontsize=10.9,fontweight='bold',color=color,annotation_clip=False,
                        arrowprops=dict(arrowstyle='-',lw=.93,color=color,shrinkA=2,shrinkB=6),
                        bbox=dict(boxstyle='round,pad=.15',fc='white',ec='none',alpha=.95),zorder=3)
    fig.add_artist(Line2D([.025,.976],[.130,.130],transform=fig.transFigure,color=light,lw=1.05))
    label(fig,.025,.090,'Each pair shows the same method at one and three currents. Both axes are logarithmic. Errors are medians over each input’s observed range.',10.9,muted)
    label(fig,.025,.048,'Times include FNO inference. FNO and TTT used batches, PINNs ran on GPU in different sessions, and numerical solvers used CPUs.',10.9,muted)
    return fig

def matched_plot():
    fig=plt.figure(figsize=(14.6,6.65))
    label(fig,.025,.932,'PINN accuracy versus time on the same materials',22,weight='bold')
    label(fig,.025,.867,'89 test materials run in the same session   ·   500 Adam updates per fit   ·   RTX 4090   ·   Lower left is better',12.4,muted)
    colors=['#536681','#00776A','#8A5BAC','#C95028']
    marks=['o','s','^','D']
    for j,(a,color,sym,name,xp) in enumerate(zip(order[2:],colors,marks,['Standard PINN','Integral start','Diffusion profile','Both changes'],[.036,.23,.409,.626])):
        fig.add_artist(Line2D([xp],[.777],transform=fig.transFigure,color=color,ls='none',marker=sym,ms=9,mec='white'))
        label(fig,xp+.014,.777,name,11.8,color,'bold')
    label(fig,.799,.777,'All four are PINNs',11.3,muted)
    for j,(key,title,ylim,yt) in enumerate([('D_rel_L2_pct',r'$D$ relative $L_2$ error (%)',(4.6,12.3),[5,7,9,11]),
                                         ('t_RMSE',r'$t_+$ RMSE',(.027,.084),[.03,.045,.06,.075]),
                                         ('c_rmse_clean_mM','Clean-field RMSE (mM)',(-5,129),[0,30,60,90,120])]):
        xp=.059+.319*j
        ax=fig.add_axes([xp,.228,.271,.395])
        label(fig,xp,.677,title,13,weight='bold')
        ax.set_xlim(1.58,3.44);ax.set_ylim(*ylim)
        ax.set_yticks(yt,[f'{t:g}' for t in yt])
        ax.set_xticks([1.75,2.25,2.75,3.25])
        ax.tick_params(length=0,labelsize=10.7,pad=6)
        ax.set_xlabel('Median seconds per fit',fontsize=11.8,labelpad=9)
        ax.grid(color=light,linewidth=.8)
        ax.axvspan(1.58,2.483,color='#F1F6FB',zorder=0)
        for k,xnorm in [(1,.24),(3,.76)]:
            ax.text(xnorm,.945,f'{k} current'+('s' if k>1 else ''),transform=ax.transAxes,ha='center',va='center',
                    color=muted,fontsize=10.6,weight='bold')
            for a,color,sym in zip(order[2:],colors,marks):
                x,y=[med('additional89',k,a,f) for f in ('total_s',key)]
                if j==2 and a in ('baseline','fno_diffusion'):
                    ax.plot(x,y,marker=sym,ms=14.5,mew=1.65,mec=color,mfc='white',ls='none',zorder=3)
                else:
                    ax.plot(x,y,marker=sym,ms=8.0 if j==2 else 9.7,mew=1.2,mec='white',mfc=color,ls='none',zorder=4)
    fig.add_artist(Line2D([.025,.976],[.111,.111],transform=fig.transFigure,color=light,lw=1.05))
    label(fig,.025,.057,'Times include the integral fit where used. The FNO prediction was cached. Some points overlap where two PINNs have nearly identical field errors.',11,muted)
    return fig

if __name__=='__main__':
    with PdfPages(out/'Error_and_computation.pdf') as pdf:
        save(main_comparison(),'error_and_time',pdf)
        save(matched_plot(),'matched_PINN_tradeoff',pdf)
        save(trade_plot(trade_data()),'benchmark300_tradeoff',pdf)
    print('Verified all row counts and numeric summaries. Exported three charts.')
