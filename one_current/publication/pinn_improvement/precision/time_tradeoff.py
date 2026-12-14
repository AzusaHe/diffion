"""Time vs property error from each of the 300 matched corrected-noise cases."""
from pathlib import Path
from statistics import median
import csv, math
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, MaxNLocator
from matplotlib.backends.backend_pdf import PdfPages

root=Path(__file__).resolve().parent
def rows(name):
    with (root/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
materials=[r for r in rows('per_material.csv') if int(r['benchmark300'])==1]
summary={(r['method'],int(r['currents'])):r for r in rows('summary.csv') if r['n']=='300'}
D,T,F='D_rel_L2_pct','t_RMSE','fit_s'
names={'baseline':'Standard PINN','balance_diffusion':'Previous combined PINN',
       'weak_v2':'Weighted integral fit','tanh':'Hybrid PINN','jax':'JAX L-BFGS-B',
       'linear':'Linear control','no_prior':'No FNO penalty'}
points={}
for k in (1,3):
    check=None
    for m in names:
        group=[r for r in materials if int(r['currents'])==k and r['method']==m]
        ids={(r['material_id'],r['noisy_sha256'],float(r['lo']),float(r['hi'])) for r in group}
        assert len(group)==len(ids)==len(set(r['material_id'] for r in group))==300
        if check is None:check=ids
        assert check==ids
        points[m,k]={}
        for v in (D,T,F):
            val=median(float(r[v]) for r in group)
            assert math.isclose(val,float(summary[m,k]['median_'+v]),rel_tol=1.e-12)
            points[m,k][v]=val

ink='#102E44';muted='#496379';grid='#DFE7ED';blue='#315EC0';teal='#007D72'
style={1:(blue,'o'),3:(teal,'D')}
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':ink,
  'axes.titlecolor':ink,'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted,
  'pdf.fonttype':42,'axes.axisbelow':True,**{'axes.spines.'+s:False for s in ('left','right','top','bottom')}})
def text(fig,x,y,s,size=12,col=ink,bold=False,ha='left'):
    fig.text(x,y,s,fontsize=size,color=col,weight='bold' if bold else 'normal',va='center',ha=ha)
def title(fig,main,sub):
    text(fig,.03,.94,main,23,bold=True)
    text(fig,.03,.874,sub,12.5,muted)
    for x,k in ((.776,1),(.88,3)):
        c,m=style[k]
        fig.add_artist(Line2D([x],[.935],transform=fig.transFigure,marker=m,ms=9,ls='',color=c))
        text(fig,x+.014,.935,f'{k} current'+('s' if k>1 else ''),12,bold=True)
def footer(fig,s1,s2):
    fig.add_artist(Line2D([.03,.97],[.13,.13],transform=fig.transFigure,color=grid,lw=1.3))
    text(fig,.03,.087,s1,11,muted)
    text(fig,.03,.047,s2,11,muted)
def setup(ax):
    ax.grid(True,which='major',lw=.9,color=grid)
    ax.tick_params(length=0,pad=7,labelsize=11)
    ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
def dot(ax,x,y,k,highlight):
    c,m=style[k]
    if highlight:ax.scatter(x,y,c=c,s=320,alpha=.14,linewidths=0,zorder=3)
    ax.scatter(x,y,c=c,marker=m,s=105 if highlight else 78,edgecolors='white',linewidths=1.1,zorder=4)
def main():
    fig=plt.figure(figsize=(14.4,7.55))
    title(fig,'Accuracy vs. computation time','300 matched materials   /   Corrected Gaussian noise   /   290 × 151 grid   /   Lower left is better')
    for j,metric in enumerate([D,T]):
        ax=fig.add_axes([.074+j*.492,.251,.399,.49])
        ax.set_title([r'Diffusivity   ·   $D$ relative $L_2$ error (%)',r'Transference number   ·   $t_+$ RMSE'][j],loc='left',fontsize=14,fontweight='bold',pad=17)
        ax.set_xscale('log');ax.set_yscale('log')
        ax.set_xlim(.005,520);ax.set_ylim([(.096,25),(.00073,.147)][j])
        ax.set_xticks([.01,.1,1,10,100],['10 ms','100 ms','1 s','10 s','100 s'])
        ys=[[.1,.2,.5,1,2,5,10,20],[.001,.002,.005,.01,.02,.05,.1]][j]
        ax.set_yticks(ys,[f'{v:g}' for v in ys])
        ax.set_xlabel('Median fit time per material',labelpad=12)
        setup(ax)
        anchors={'baseline':(7.1,[12,.082][j],'left'),
                 'balance_diffusion':(1.55,[4.2,.031][j],'right'),
                 'weak_v2':(.006,[.68,.0045][j],'left'),
                 'tanh':(.275,[.188,.00137][j],'left'),
                 'jax':(87,[.56,.00375][j],'center')}
        for m,(tx,ty,ha) in anchors.items():
            pair=[(points[m,k][F],points[m,k][metric]) for k in (1,3)]
            ax.plot(*zip(*pair),lw=1.8,color='#849BAB',zorder=2)
            for k,(x,y) in zip((1,3),pair):dot(ax,x,y,k,m=='tanh')
            x,y=pair[1 if m=='tanh' else 0]
            ax.annotate(names[m],xy=(x,y),xytext=(tx,ty),ha=ha,va='center',weight='bold',
                color=teal if m=='tanh' else ink,fontsize=12.5 if m=='tanh' else 11.6,
                bbox=dict(facecolor='white',edgecolor='none',pad=1.5,alpha=.95),
                arrowprops=dict(arrowstyle='-',lw=1,color='#8CA0AE',shrinkB=7,shrinkA=2),zorder=5)
    footer(fig,'Both axes are logarithmic. Each marker shows median time and median error over the same 300 materials. Errors use each input’s observed range.',
           'Times exclude cached FNO inference. The two earlier PINNs ran on GPU. The hybrid, integral fit and JAX ran on CPU under different worker loads.')
    return fig
def detail():
    fig=plt.figure(figsize=(14.4,8.35))
    title(fig,'How much do the controls differ?','300 matched materials   /   Same corrected-noise inputs   /   Each panel has its own linear scales')
    for row,k in enumerate((1,3)):
        for j,metric in enumerate([D,T]):
            ax=fig.add_axes([.09+j*.49,.589-row*.353,.375,.191])
            xlo,xhi=[(51.9,56.7),(141,156)][row]
            ylo,yhi=[[(.269,.334),(.001665,.00208)],[(.162,.178),(.001206,.001255)]][row][j]
            ax.set_xlim(xlo,xhi);ax.set_ylim(ylo,yhi)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.ticklabel_format(axis='y',useOffset=False,style='plain')
            ax.set_xticks([[52,53,54,55,56],[142,145,148,151,154]][row])
            setup(ax)
            ax.set_title(['1 current','3 currents'][row]+'    /    '+[r'$D$ relative $L_2$ error (%)',r'$t_+$ RMSE'][j],loc='left',fontsize=13,weight='bold',pad=11)
            if row==1:ax.set_xlabel('Median fit time per material (ms)',labelpad=10)
            y=points['jax',k][metric]
            ax.axhline(y,lw=1.3,color='#8B6043',ls='--')
            ax.text(xlo+.025*(xhi-xlo),y,'JAX error',fontsize=10.4,color='#815234',va='center',bbox=dict(fc='white',ec='none',pad=1))
            for m in ('linear','no_prior','tanh'):
                x=1000*points[m,k][F];y=points[m,k][metric]
                dot(ax,x,y,k,m=='tanh')
                offsets={'tanh':(-4,-18),'linear':(10,6),'no_prior':(-12,12)} if row==0 else {'tanh':(7,-19),'linear':(-4,16),'no_prior':(6,17)}
                if row==1 and j==1:offsets.update(linear=(0,-17),no_prior=(51,-9),tanh=(-11,-19))
                if row==1 and j==0:offsets['no_prior']=(20,17)
                off=offsets[m]
                ax.annotate(names[m],(x,y),xytext=off,textcoords='offset points',va='center',
                  ha='center' if m!='linear' or row else 'left',fontsize=11.2,weight='bold' if m=='tanh' else 'normal',
                  color=teal if m=='tanh' else ink,bbox=dict(fc='white',ec='none',pad=.6,alpha=.95))
    footer(fig,'The linear control removes the tanh activation. The other control keeps the FNO initialization and removes the penalty for departing from it.',
           'Dashed lines mark JAX median errors. JAX fit times of 76.87 s and 234.03 s fall outside these millisecond ranges.')
    return fig
if __name__=='__main__':
    with PdfPages(root/'time_tradeoff.pdf') as pdf:
        for fn,name in [(main,'time_tradeoff'),(detail,'time_controls')]:
            fig=fn()
            fig.savefig(root/(name+'.png'),dpi=175,facecolor='white')
            pdf.savefig(fig)
            plt.close(fig)
