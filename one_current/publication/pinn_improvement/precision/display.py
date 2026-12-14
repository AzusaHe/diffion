"""Render the comparison from the checked material-level tables."""
from experiment import *
from collect import D,T,C,W,methods
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from matplotlib.backends.backend_pdf import PdfPages
ink='#102E44';sub='#496379';blue='#325CBD';teal='#007E74';line='#D9E3EA'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelcolor':ink,
    'xtick.color':sub,'ytick.color':sub,'text.color':ink,'axes.titlecolor':ink,
    'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.bottom':False,'axes.spines.left':False,'axes.axisbelow':True})
labels=dict(fno='FNO alone',baseline='Standard PINN',balance_diffusion='Previous combined PINN',
    weak_v2='Weighted integral fit',linear='Linear spectral control',no_prior='Hybrid without penalty',
    tanh='Conservative hybrid PINN',jax='JAX L-BFGS-B')
def text(fig,x,y,msg,size=11,colour=ink,bold=False,**kw):
    return fig.text(x,y,msg,fontsize=size,color=colour,fontweight='bold' if bold else 'normal',va='center',**kw)
def horizontal(fig,y):
    fig.add_artist(Line2D([.027,.976],[y,y],transform=fig.transFigure,color=line,lw=1.15))
def key(fig):
    for x,k,col in ((.772,'1 current',blue),(.874,'3 currents',teal)):
        fig.add_artist(Line2D([x],[.933],transform=fig.transFigure,color=col,marker='o',ms=8,ls=''))
        text(fig,x+.013,.933,k,11.5,bold=True)
s={(int(r['n']),int(r['currents']),r['method']):r for r in rows(HERE/'summary.csv')}
def val(n,k,m,q,stat='median'):
    v=s[n,k,m][stat+'_'+q]
    return float(v) if v else None
def compare():
    fig=plt.figure(figsize=(14.5,8.0))
    text(fig,.027,.937,'Transport error and refinement time',23,bold=True)
    text(fig,.027,.873,'300 matched test materials   /   Corrected Gaussian noise   /   290 × 151 grid   /   Medians   /   Lower is better',12,sub)
    key(fig)
    entries=methods[1:]
    y0=.184;h=.575
    text(fig,.027,.798,'Method',12,bold=True)
    xs=[.253,.495,.737]
    for xx,header in zip(xs,[r'$D$ relative $L_2$ error (%)',r'$t_+$ RMSE','Seconds per fit']):
        text(fig,xx,.798,header,12,bold=True)
    horizontal(fig,.762)
    for idx,m in enumerate(entries):
        y=y0+(len(entries)-idx-.5)*h/len(entries)
        if m=='tanh':
            fig.add_artist(Rectangle((.027,y-.039),.949,.078,transform=fig.transFigure,
                                     facecolor='#E6F5F0',edgecolor='none',zorder=-5))
        if idx==2:horizontal(fig,y+.041)
        text(fig,.032,y,labels[m],12.1,teal if m=='tanh' else ink,m in ['tanh','jax'])
    for j,(x,q,limits,ticks) in enumerate(zip(xs,[D,T,'fit_s'],[(.12,24),(.0009,.12),(.006,470)],
               [[.2,.5,1,3,10],[.001,.003,.01,.03,.1],[.01,.1,1,10,100]])):
        ax=fig.add_axes([x,y0,.163,h],facecolor='none')
        ax.set_xscale('log')
        ax.set_xlim(*limits);ax.set_ylim(-.5,len(entries)-.5)
        ax.set_yticks([]);ax.set_xticks(ticks,[f'{v:g}' for v in ticks])
        ax.xaxis.set_minor_locator(NullLocator());ax.tick_params(length=0,pad=7,labelsize=10.5)
        ax.grid(axis='x',color=line,lw=1)
        for idx,m in enumerate(entries):
            y=len(entries)-1-idx
            v1,v3=[val(300,k,m,q) for k in (1,3)]
            ax.plot([v1,v3],[y+.153,y-.153],lw=1.5,color='#9DAEBE',zorder=2)
            for k,dy,v,col in [(1,.153,v1,blue),(3,-.153,v3,teal)]:
                ax.scatter(v,y+dy,color=col,edgecolors='white',linewidth=.65,s=64 if m=='tanh' else 49,zorder=3)
                show=(f'{v:.3f}' if j==0 else f'{v:.5f}' if j==1 else (f'{v:.3f}' if v<1 else f'{v:.2f}'))
                text(fig,x+.222,y0+(y+dy+.5)*h/len(entries),show,11.2,col,m in ['jax','tanh'],ha='right')
    horizontal(fig,.12)
    text(fig,.027,.082,'Logarithmic axes. Property errors use each input’s observed concentration range. Fit times exclude cached FNO inference.',11.1,sub)
    text(fig,.027,.043,'New fits and JAX used CPUs in separate runs with different worker loads. The two earlier PINNs used a GPU and 500 Adam updates.',11.1,sub)
    return fig

def paired():
    data=rows(HERE/'per_material.csv')
    fig=plt.figure(figsize=(14.5,7.2))
    text(fig,.027,.932,'How often did the hybrid match JAX?',22,bold=True)
    text(fig,.027,.863,'Each point represents one material. Points below the diagonal have smaller errors with the hybrid.',12,sub)
    key(fig)
    for j,q in enumerate([D,T]):
        left=.076+.49*j
        ax=fig.add_axes([left,.203,.385,.565])
        ax.set_xscale('log');ax.set_yscale('log')
        for k,col in [(1,blue),(3,teal)]:
            a,b=[[float(r[q]) for r in data if int(r['currents'])==k and r['method']==m and r['benchmark300']=='1'] for m in ('jax','tanh')]
            assert len(a)==len(b)==300
            ax.scatter(a,b,c=col,alpha=.58,s=14,linewidths=.0)
        limits=(.003,16) if not j else (.00002,.14)
        ax.plot(limits,limits,'--',color=ink,lw=1.,zorder=0)
        ax.set_xlim(*limits);ax.set_ylim(*limits)
        xt=[.01,.1,1,10] if not j else [.0001,.001,.01,.1]
        for fun in (ax.set_xticks,ax.set_yticks):fun(xt,[f'{a:g}' for a in xt])
        ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(length=0,pad=6)
        ax.grid(True,color=line,lw=.8)
        ax.set_xlabel('JAX L-BFGS-B',labelpad=8)
        ax.set_ylabel('Conservative hybrid',labelpad=8)
        ax.set_title(r'$D$ relative $L_2$ error (%)' if not j else r'$t_+$ RMSE',loc='left',weight='bold',pad=10)
    horizontal(fig,.094)
    text(fig,.027,.047,'The hybrid lowered both errors on 160 of 300 materials at one current and 139 of 300 at three. All JAX outcomes are included.',11.6,sub)
    return fig

if __name__=='__main__':
    with PdfPages(HERE/'figures.pdf') as pdf:
        for fn,name in [(compare,'accuracy_cost'),(paired,'paired_errors')]:
            fig=fn()
            fig.savefig(HERE/f'{name}.png',dpi=155)
            pdf.savefig(fig)
            plt.close(fig)
