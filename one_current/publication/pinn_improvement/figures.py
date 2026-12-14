"""Paired pilot figure and two tables of supporting 300-material diagnostics."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
BENCH=HERE.parents[1]/"clean_gaussian"


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (HERE/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def audit():
    records=rows(BENCH/"jax290_results/materials.csv")
    condition=[]
    times=[]
    all_ids=None
    for domain in ("clean","gaussian_noisy"):
        for k in (1,3):
            ids=set()
            for row in records:
                if (row["domain"],row["currents"],row["start"])!=(domain,str(k),"fno"):
                    continue
                lo,hi=max(0,float(row["observed_c_min"])),min(2,float(row["observed_c_max"]))
                u=np.linspace(lo/2,hi/2,301)
                B=np.stack([(1-u)**3,3*u*(1-u)**2,3*u**2*(1-u),u**3],1)
                mid=int(row["material_id"])
                ids.add(mid)
                condition.append(dict(domain=domain,currents=k,material_id=mid,
                    span_M=(hi-lo)*3,basis_condition_2=np.linalg.cond(B)))
            assert len(ids)==300 and (all_ids is None or all_ids==ids)
            all_ids=ids
            subset=condition[-300:]
            print(domain,k,np.median([r["span_M"] for r in subset]),
                  np.median([r["basis_condition_2"] for r in subset]),
                  sum(r["basis_condition_2"]>100 for r in subset))
            for start in ("fno","center"):
                for method in ("standard","correction_w001","correction_w1","correction_w100"):
                    source=f"{domain}__{k}__{method}__{start}__anchor0.npz"
                    with np.load(BENCH/"pinn290_refinement_results"/source) as z:
                        vals=z["elapsed_s"]
                        assert vals.size==300 and (vals>0).all()
                        np.testing.assert_allclose(vals,z["stage1_s"]+z["stage2_s"])
                        times.append(dict(domain=domain,currents=k,method=method,start=start,
                            n=vals.size,mean_s=vals.mean(),median_s=np.median(vals),
                            sum_min=vals.sum()/60,source=source))
    save("conditioning_300.csv",condition)
    save("historical_timings_300.csv",times)


def paired():
    data=rows(HERE/"per_material.csv")
    ids=sorted(set(int(r["material_id"]) for r in data))
    assert len(ids)==8
    lookup={(int(r["currents"]),int(r["material_id"]),r["method"]):r for r in data}
    y=np.arange(8)[::-1]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.2,"text.color":"#183346",
                         "axes.labelcolor":"#183346","xtick.color":"#344c5b","ytick.color":"#344c5b"})
    fig,axs=plt.subplots(2,3,figsize=(8.15,4.45))
    cols=[("D_rel_L2_pct",r"$D$ relative error (%)",24,[0,5,10,15,20]),
          ("t_RMSE",r"$t_+$ RMSE",.142,[0,.04,.08,.12]),
          ("c_rmse_clean_mM","Field RMSE (mM)",195,[0,50,100,150])]
    for i,k in enumerate((1,3)):
        for j,(field,title,xmax,xticks) in enumerate(cols):
            ax=axs[i,j]
            if not i:
                ax.set_title(title,fontsize=10.7,fontweight="bold",pad=6)
            left,right=[np.array([float(lookup[k,mid,m][field]) for mid in ids])
                        for m in ("baseline","balance_diffusion")]
            assert max(max(left),max(right))<xmax
            ax.hlines(y,left,right,color="#93aab6",linewidth=1.4,zorder=1)
            ax.scatter(left,y,marker="o",s=20,edgecolor="#ad5119",linewidths=1.25,
                       facecolor="white",zorder=2)
            ax.scatter(right,y,marker="D",s=19,color="#096c70",zorder=3)
            ax.set_yticks(y,ids if j==0 else [""]*8)
            ax.set_ylim(-.46,7.46)
            ax.set_xticks(xticks,[str(v) for v in xticks])
            ax.set_xlim(-xmax*.018,xmax)
            ax.tick_params(length=0,pad=4)
            if j==0: ax.set_ylabel("1 current" if k==1 else "3 currents",fontweight="bold",labelpad=6)
            ax.set_axisbelow(True)
            ax.grid(axis="x",linewidth=.6,color="#dce4e9")
            for sp in ax.spines.values(): sp.set_visible(False)
    handles=[Line2D([],[],marker="o",markersize=5.5,mfc="white",mec="#ad5119",mew=1.3,ls="none",label="Standard PINN"),
             Line2D([],[],marker="D",markersize=5.0,color="#096c70",ls="none",label="Integral start + diffusion profile")]
    fig.legend(handles=handles,loc="lower center",ncol=2,frameon=False,handletextpad=.25,borderaxespad=.08)
    fig.subplots_adjust(left=.084,right=.995,bottom=.136,top=.914,wspace=.085,hspace=.27)
    fig.savefig(HERE/"paired_errors.png",dpi=330,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    audit()
    paired()
