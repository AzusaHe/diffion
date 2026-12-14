"""Render the corrected-noise trajectory selected for material 239.

Run with python trajectory.py [path-to-Project]. Uses the archived test selection
and its native observations only. Each colored tile is one measured bin at
one valid recorded time. No interpolation or smoothing is applied to the data.
"""
from pathlib import Path
import os,sys
import numpy as np
out=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(out/'.trajectory_mpl')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib import patheffects as pe

root=Path(sys.argv[1]) if len(sys.argv)>1 else out.parents[3]
mid=239
with np.load(out.parents[1]/'clean_gaussian/corrected_noisy_results/material_index.npz') as idx:
    ix,=np.flatnonzero(idx['ids']==mid)
    assert ix in np.flatnonzero(idx['split']=='test')[:300]
    j=int(idx['chosen'][ix,0])
    iota=idx['iota'][ix,0]
archive,=(root/'latest_synthetic_ml/data/Corrected_noisy_data/290_151_noised').rglob(f'material_{mid:06d}.npz')
with np.load(archive) as z:
    assert z['iota'][j]==iota and z['material_sample_id']==mid
    current=z['current_density_a_m2'][j]/10
    valid=z['valid_time_mask'][j]
    x=z['x_cells_nd']*.580
    edges=z['x_faces_nd']*.580
    t=z['time_s'][valid]/60
    c=z['concentration_nd'][j,valid].astype(float)*3.
    assert c.shape==(98,290) and np.isfinite(c).all()
    np.testing.assert_allclose(x,(edges[:-1]+edges[1:])/2,atol=1.e-7)
    np.testing.assert_allclose(t,np.arange(0,389,4))
print('Material, current density [mA/cm2], dimensions:', mid,current,c.shape)
chosen=[0,10,24,97]
for k in chosen:
    print('min, left and right bin concentrations [M]:',t[k],c[k,0],c[k,-1])

ink='#122638'
grid='#D6DEE2'
series=['#374957','#765099','#007363','#B74C20']
mpl.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'stix',
    'font.size':8.1,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,
    'xtick.color':ink,'ytick.color':ink,'axes.axisbelow':True,
    **{'axes.spines.'+k:False for k in ['top','bottom','left','right']}})
fig=plt.figure(figsize=(6.4,3.4),dpi=280)
a=fig.add_axes([.098,.171,.311,.671])
b=fig.add_axes([.578,.171,.303,.671])
bar=fig.add_axes([.906,.171,.020,.671])
for ax in (a,b):
    ax.set_xlim(0,edges[-1])
    ax.set_xticks([0,.145,.29,.435,.58],['0','0.145','0.29','0.435','0.58'])
    ax.tick_params(length=0,labelsize=7.6,pad=4)
    ax.set_xlabel(r'Position $x$ [mm]',labelpad=5)
a.set_title('(a)  Four concentration profiles',loc='left',weight='bold',fontsize=8.7,pad=14)
b.set_title('(b)  All 98 profiles over time',loc='left',weight='bold',fontsize=8.7,pad=14)
a.set_ylabel(r'Concentration $c$ [M]',labelpad=5)
a.set_ylim(1.67,4.43)
a.set_yticks([1.8,2.2,2.6,3.0,3.4,3.8,4.2])
a.grid(color=grid,lw=.45)
for i,(k,col) in enumerate(zip(chosen,series)):
    a.plot(x,c[k],c=col,lw=1.32,solid_capstyle='round')
    a.text(1.022,c[k,-1],f'{t[k]:.0f} min',transform=a.get_yaxis_transform(),ha='left',va='center',
           color=col,weight='bold',fontsize=7.3)

cmap=LinearSegmentedColormap.from_list('salt',['#244E88','#6DA5CF','#FAF9F5','#F3AE72','#AA3F1A'],N=512)
norm=TwoSlopeNorm(3.,vmin=1.75,vmax=4.35)
t_edges=np.r_[t[0]-2,t+2]
im=b.pcolormesh(edges,t_edges,c,shading='flat',cmap=cmap,norm=norm,rasterized=True,antialiased=False)
b.set_ylim(t_edges[0],t_edges[-1])
b.set_ylabel(r'Time $t$ [min]',labelpad=3)
b.set_yticks([0,40,96,200,300,388])
b.tick_params(axis='y',pad=7.7)
for lab in b.get_yticklabels():
    if int(lab.get_text()) in t[chosen]:
        ix=list(t[chosen]).index(int(lab.get_text()))
        lab.set_color(series[ix])
        lab.set_weight('bold')
for k,col in zip(chosen,series):
    b.plot([-.043,0],[t[k]]*2,transform=b.get_yaxis_transform(),lw=1.45,c=col,
           solid_capstyle='butt',clip_on=False)
    b.axhline(t[k],color=col,lw=.75,ls=(0,(3,2)),path_effects=[pe.Stroke(linewidth=1.5,foreground='white'),pe.Normal()])
cb=fig.colorbar(im,cax=bar,ticks=[1.8,2.4,3.,3.6,4.2])
cb.outline.set_visible(False)
bar.tick_params(labelsize=7.2,length=0,pad=3)
bar.set_title(r'$c$ [M]',fontsize=8.1,pad=6)
fig.savefig(out/'trajectory.png',dpi=280,facecolor='white')
plt.close(fig)
