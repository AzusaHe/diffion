"""Rebuild the article graphics from fixed test estimates without training."""
from pathlib import Path
import numpy as np
import csv
import os
os.environ['MPLCONFIGDIR']=str(Path(__file__).resolve().parent/'hybrid_mpl')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.lines import Line2D
here=Path(__file__).resolve().parent
output=here
data=here.parent/'pinn_improvement/precision'
def read(p):
    with p.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
R=read(data/'per_material.csv')
R={(int(r['material_id']),int(r['currents']),r['method']):r for r in R if r['benchmark300']=='1' and r['currents']=='1'}
with np.load(here.parents[1]/'clean_gaussian/corrected_noisy_results/material_index.npz') as z:
    inds=np.flatnonzero(z['split']=='test')[:300]
    ids=z['ids'][inds]
    truth=dict(zip(ids,z['theta'][inds]))
assert len(R)==len(ids)*8==2400
D,T,F='D_rel_L2_pct','t_RMSE','fit_s'
def values(k,m,q):
    return np.array([float(R[mid,k,m][q]) for mid in ids])
ink='#122638';cool='#13685F';blue='#305AA4';orange='#A85327';gray='#607383';grid='#D6DEE2'
mpl.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'stix','font.size':8,'text.color':ink,
    'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42,
    'axes.axisbelow':True,**{'axes.spines.'+s:False for s in ('left','right','top','bottom')}})
def setup(ax):
    ax.grid(True,which='major',lw=.45,color=grid)
    ax.tick_params(length=0,pad=4,labelsize=7.6)
    ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
def finish(fig,name):
    fig.set_size_inches(np.ceil(np.array(fig.get_size_inches())*235.0)/235.0)
    fig.savefig(here/'fig3methods.png',dpi=235)
    plt.close(fig)

def support():
    mid=239
    row=R[mid,1,'no_prior']
    a,b=(float(row[q])*3 for q in ('lo','hi'))
    x=np.linspace(a,b,301)
    u=x/6
    B=np.stack([(1-u)**3,3*u*(1-u)**2,3*u**2*(1-u),u**3],1)
    def properties(z):
        return np.array([.1*20**(B@z[:4]),1.25*(B@z[4:])-.25])
    Y={'ref':properties(truth[mid])}
    for m in ('fno','no_prior','jax'):
        r=R[mid,1,m]
        assert all(row[k]==r[k] for k in ('lo','hi','current_indices','valid_frames','noisy_sha256'))
        Y[m]=properties(np.array([float(r['theta_'+str(h)]) for h in range(8)]))
        delta=Y[m]-Y['ref']
        de=100*np.linalg.norm(delta[0])/np.linalg.norm(Y['ref'][0])
        te=np.sqrt(np.mean(delta[1]**2))
        np.testing.assert_allclose([de,te],[float(r[D]),float(r[T])],rtol=1e-9)
        print(m,de,te)
    print(mid,a,b,row['valid_frames'])
    f=plt.figure(figsize=(6.64,2.56))
    for j in (0,1):
        ax=f.add_axes([.074+j*.502,.215,.40,.565])
        ax.set_xlim(a,b)
        ax.set_xticks([2,2.5,3,3.5,4])
        ax.set_title([r'(a)  $\mathcal{D}(c)$  [$10^{-7}$ cm$^2$/s]',r'(b)  $t_+^0(c)$'][j],loc='left',fontsize=8.5,pad=6,weight='bold')
        ax.plot(x,Y['ref'][j],label='Reference',color=ink,lw=2.25)
        ax.plot(x,Y['fno'][j],label='FNO start',color=blue,lw=1.6,ls=(0,(1.2,1.6)))
        ax.plot(x,Y['no_prior'][j],label='Hybrid method',color='#42B69C',lw=1.35,ls=(0,(5,2.8)))
        ax.plot(x,Y['jax'][j],label='JAX L-BFGS-B',color=orange,ls='none',marker='o',ms=4.15,markeredgewidth=.95,mfc='white',markevery=(13,34))
        ax.margins(y=.12)
        ax.set_xlabel(r'$c$ [M]',labelpad=4)
        setup(ax)
    f.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.505,1.018),frameon=False,ncol=4,handletextpad=.5,columnspacing=1.2,fontsize=7.6)
    finish(f,'coverage')

if __name__ == '__main__':
    support()
