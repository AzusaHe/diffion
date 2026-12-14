from pathlib import Path
import os, json
here=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(here/'mpl_wins')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
mpl.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'stix','font.size':8,'text.color':'#122638','xtick.color':'#122638','ytick.color':'#122638','axes.labelcolor':'#122638'})
r=json.loads((here/'seven_results.json').read_text())
r['no_prior']['label']='Hybrid method'
v=[r[k] for k in ['baseline','bo','cmaes','nm','jax','no_prior']]
f=plt.figure(figsize=(6.4,2.66),dpi=300)
ax=f.add_axes([.27,.176,.714,.69])
clr=['#116c60','#a4c9e8','#e5e9ef']
lbl=['Both errors lower','Only one lower','Neither lower']
for k,row in enumerate(v):
    a,b,c,d=row['nt']
    n=[a,b+c,d]
    assert sum(n)==300
    left=0
    for i,val in enumerate(n):
        if val:
            ax.barh(5-k,val,height=.705,left=left,color=clr[i],linewidth=.8,edgecolor='white')
            ax.text(left+val/2,5-k,str(val),va='center',ha='center',fontsize=7.4 if val<=16 else 8.4,weight='bold' if i==0 else 'normal',color='white' if i==0 else '#142d43')
        left+=val
ax.set_xlim(0,300);ax.set_ylim(-.55,5.55)
ax.set_yticks(np.arange(6)[::-1],[x['label'] for x in v])
ax.set_xticks([0,50,100,150,200,250,300])
ax.set_xlabel("Number of materials",labelpad=3,fontsize=8.5)
ax.tick_params(length=0,pad=3);ax.tick_params(axis='y',labelsize=8.3)
ax.spines[:].set_visible(False);ax.grid(axis='x',lw=.45,color='#dce4e9');ax.set_axisbelow(True)
f.legend([Patch(color=c) for c in clr],lbl,loc='upper center',bbox_to_anchor=(.52,1.006),ncol=3,frameon=False,handlelength=1.5,fontsize=8.4)
f.savefig(here/'fig4methods.png',dpi=300)
