"""Assemble a portable benchmark report from predictions and recorded wall times."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .corrected_noise_report import add_corrected_view, apply_corrected, archive_runs, corrected_exports
    from .derivative_report import PAIRED, build_comparison
    from .equal_budget_report import build_equal_budget
    from .fine_df_report import build_fine_df
    from .fine_cv_report import add_fine_cv_view, build_fine_cv
    from .fine_cv_width_report import add_width_view, build_width_comparison
    from .fine_cv_budget_report import add_budget_view, build_budget_comparison
    from .fine_cv_cohort_report import add_cohort_view, build_cohort_report
    from .fine_cv_w001_report import build_w001_report
    from .grid_comparison_report import GRIDS, build_grids, model_name, slug_for, supervised_architecture
    from .report290_layout import apply_layout
    from .native290_report import attach as attach_native290
else:
    from corrected_noise_report import add_corrected_view, apply_corrected, archive_runs, corrected_exports
    from derivative_report import PAIRED, build_comparison
    from equal_budget_report import build_equal_budget
    from fine_df_report import build_fine_df
    from fine_cv_report import add_fine_cv_view, build_fine_cv
    from fine_cv_width_report import add_width_view, build_width_comparison
    from fine_cv_budget_report import add_budget_view, build_budget_comparison
    from fine_cv_cohort_report import add_cohort_view, build_cohort_report
    from fine_cv_w001_report import build_w001_report
    from grid_comparison_report import GRIDS, build_grids, model_name, slug_for, supervised_architecture
    from report290_layout import apply_layout
    from native290_report import attach as attach_native290

HERE = Path(__file__).resolve().parent
DOMAINS = ("clean", "gaussian_noisy")
BASE = ["mlp","mlp_ttt","fno","fno_ttt","cnn"]
SOLVER = ["lbfgs_"+s for s in ("center","mlp","mlp_ttt","fno","fno_ttt")]
SOLVER += [m+"_"+s for m in ("nm","cmaes","bo") for s in ("center","fno_ttt")]
PILOT = ["pinn_"+m+"_"+s for m in ("standard_c","standard_cv","staged_c_w1","staged_c_w100",
         "staged_cv_w1","staged_cv_w100","data_first","fine") for s in ("center","fno_ttt")]
PILOT += ["pinn_"+m+"_fno_ttt" for m in ("data_correction","solver_correction","solver_correction_weight1")]
ORDER = BASE + SOLVER + PILOT + ["cnn_pinn"]
NAMES = dict(mlp="MLP",fno="FNO",cnn="CNN",mlp_ttt="MLP + TTT",fno_ttt="FNO + TTT",
             cnn_pinn="CNN → staged PINN",center="Center")
PINN_NAMES = dict(standard_c="Standard · c",standard_cv="Standard · c and v",staged_c_w1="Staged · c · w = 1",
         staged_c_w100="Staged · c · w = 100",staged_cv_w1="Staged · c and v · w = 1",
         staged_cv_w100="Staged · c and v · w = 100",data_first="Data-first",fine="Data-first · fine grid",
         data_correction="Data-first + correction",solver_correction="Solver + correction · wᴅ = 0.01",
         solver_correction_weight1="Solver + correction · wᴅ = 1",frozen="Two-stage · frozen fields")


def label(s):
    if s in NAMES: return NAMES[s]
    start=next(k for k in ("fno_ttt","mlp_ttt","mlp","fno","center") if s.endswith("_"+k))
    method=s[:-len(start)-1]
    if method.startswith("pinn_"): name=PINN_NAMES[method[5:]]
    else: name={"lbfgs":"L-BFGS-B","bo":"Bayesian optimization","cmaes":"CMA-ES","nm":"Nelder–Mead"}[method]
    return f"{name} ({NAMES[start]} start)"


def errors(estimate,truth,lo,hi):
    estimate,truth,lo,hi = (np.asarray(x,dtype=np.float64) for x in (estimate,truth,lo,hi))
    low,high=np.maximum(lo,0),np.minimum(hi,2)
    if not np.all(high>low): raise ValueError("Empty property interval")
    u=np.linspace(low/2,high/2,301,axis=1)
    b=np.stack(((1-u)**3,3*u*(1-u)**2,3*u**2*(1-u),u**3),axis=2)
    def curves(theta):
        d=1e-12*np.exp(np.log(20)*np.einsum("ntk,nk->nt",b,theta[:,:4]))
        t=-.25+1.25*np.einsum("ntk,nk->nt",b,theta[:,4:])
        return d,t
    d,t=curves(estimate);dt,tt=curves(truth)
    return 100*np.linalg.norm(d-dt,axis=1)/np.linalg.norm(dt,axis=1),np.sqrt(np.mean((t-tt)**2,axis=1))


def read(path): return json.loads(path.read_text(encoding="utf-8"))


def write_report(payload, destination, html=None, *, jax_results=None):
    if html is None:
        html=(HERE/"report_template.html").read_text(encoding="utf-8")
        for token, source in (("__DERIVATIVE_VIEW__", "derivative_view.js"), ("__GRID_VIEW__", "grid_comparison_view.js"),
                              ("__FINE_DF_VIEW__", "fine_df_view.js")):
            html=html.replace(token,(HERE/source).read_text(encoding="utf-8"))
    if payload.get("fine_cv"):
        html = add_fine_cv_view(HERE, html)
    if payload.get("fine_cv_width"):
        html = add_width_view(HERE, html)
    if payload.get("fine_cv_budget"):
        html = add_budget_view(HERE, html)
    if payload.get("fine_cv_300"):
        html = add_cohort_view(HERE, html)
    if payload.get("fine_cv_w001"):
        old = "DB.fine_cv_300.accuracy_csv_append]"
        new = "DB.fine_cv_300.accuracy_csv_append,DB.fine_cv_w001.accuracy_csv_append]"
        if old not in html and new not in html:
            raise ValueError("Missing 300-material Accuracy CSV export.")
        html = html.replace(old, new)
    if payload.get("corrected_noisy"):
        attach_native290(HERE, payload, jax_results)
        html = add_corrected_view(HERE, html)
        html = apply_layout(HERE, html)
    data=json.dumps(payload,allow_nan=False,ensure_ascii=False,separators=(",",":")).replace("</","<\\/")
    temp=destination.with_suffix(".building.html")
    temp.write_text(html.replace("__BENCHMARK_DATA__",data),encoding="utf-8")
    temp.replace(destination)


def refresh_corrected(preview):
    """Re-score compact corrected archives from a checkout containing the published full report."""
    source=HERE/"Clean_Gaussian_Benchmark.html"
    marker='<script id="benchmark" type="application/json">'
    prefix,content=source.read_text(encoding="utf-8").split(marker,1)
    encoded,suffix=content.split("</script>",1)
    payload=json.loads(encoded)
    revised=apply_corrected(HERE,payload,errors)
    if revised is None:
        raise ValueError("No grid has all twelve corrected supervised fits and the required training provenance.")
    directory=HERE/"cache/corrected_noise_review" if preview else HERE
    directory.mkdir(parents=True,exist_ok=True)
    destination=directory/source.name
    write_report(payload,destination,prefix+marker+"__BENCHMARK_DATA__</script>"+suffix)
    export_corrected(payload,directory)
    print(destination, "corrected widths", revised["completed_widths"])


def refresh_native290(preview, jax_results=None):
    """Refresh independently completed 290-grid studies in the published portable report."""
    source = HERE / "Clean_Gaussian_Benchmark.html"
    marker = '<script id="benchmark" type="application/json">'
    prefix, content = source.read_text(encoding="utf-8").split(marker, 1)
    data, suffix = content.split("</script>", 1)
    payload = json.loads(data)
    directory = HERE / "cache/native290_preview" if preview else HERE
    directory.mkdir(parents=True, exist_ok=True)
    write_report(payload, directory/source.name, prefix+marker+"__BENCHMARK_DATA__</script>"+suffix, jax_results=jax_results)
    path = directory / "all_accuracy_cost.csv"
    temp = path.with_suffix(".building.csv")
    temp.write_bytes(payload["corrected_noisy"]["all_accuracy_csv"].encode("utf-8"))
    temp.replace(path)
    print(directory/source.name, {k:len(payload.get(k, {}).get("rows", []))
                                  for k in ("cross290", "jax290", "zirong_jax290")})


def export_corrected(payload,directory):
    for name,content in corrected_exports(payload).items():
        dest=directory/name
        pending=dest.with_suffix(".building.csv")
        pending.write_bytes(content.encode("utf-8"))
        pending.replace(dest)


def refresh_fine(preview):
    """Update the derivative-free study while retaining the published historical payload."""
    source = HERE / "Clean_Gaussian_Benchmark.html"
    html = source.read_text(encoding="utf-8")
    marker = '<script id="benchmark" type="application/json">'
    payload = json.loads(html.split(marker, 1)[1].split("</script>", 1)[0])
    payload["fine_df"] = build_fine_df(HERE, payload["materials"], archive_runs(HERE,payload), errors, payload["equal_budget"], preview)
    conditions = (payload["fine_df"] or {}).get("conditions", [])
    if not preview and len(conditions) != 60:
        raise ValueError(f"Expected all 60 fine-grid conditions, found {len(conditions)}")
    payload.setdefault("grid_comparison", dict(rows=[], csv="", accuracy_csv_append="", preparation={}))
    if payload.get("corrected_noisy"):
        apply_corrected(HERE,payload,errors)
    destination = HERE / "cache/report_preview.html" if preview else source
    write_report(payload, destination)
    if not preview and payload.get("corrected_noisy"):
        export_corrected(payload,HERE)
    print(destination, len(conditions), "fine-grid conditions")


def refresh_fine_cv(preview, width_only=False, budget_only=False, cohort_only=False, w001_only=False):
    source = HERE / "Clean_Gaussian_Benchmark.html"
    marker = '<script id="benchmark" type="application/json">'
    prefix, content = source.read_text(encoding="utf-8").split(marker, 1)
    encoded, suffix = content.split("</script>", 1)
    payload = json.loads(encoded)
    if w001_only:
        key = "fine_cv_w001"
        study = build_w001_report(HERE, payload, errors, preview)
    elif cohort_only:
        key = "fine_cv_300"
        study = build_cohort_report(HERE, payload, errors, preview)
    elif budget_only:
        key = "fine_cv_budget"
        study = build_budget_comparison(HERE, payload, errors, preview)
    elif width_only:
        key = "fine_cv_width"
        study = build_width_comparison(HERE, payload, errors, preview)
    else:
        key = "fine_cv"
        study = build_fine_cv(HERE, payload["materials"], payload["runs"], errors, payload["equal_budget"], preview)
    if not study:
        raise ValueError(f"{key} requires all {4 if w001_only else 24} saved conditions.")
    payload[key] = study
    if payload.get("corrected_noisy"):
        apply_corrected(HERE,payload,errors)
    destination = HERE / "cache/report_preview.html" if preview else source
    write_report(payload, destination, prefix + marker + "__BENCHMARK_DATA__</script>" + suffix)
    if not preview and payload.get("corrected_noisy"):
        export_corrected(payload,HERE)
    print(destination, len(study["rows"]), key, "conditions")

def format_schedule(metadata):
    text=metadata["description"]
    if "Budgeted rerun: " not in text:
        return
    header,encoded=text.split("Budgeted rerun: ",1)
    schedule,end=json.JSONDecoder().raw_decode(encoded)
    stages=[(schedule.get(k,0),name) for k,name in (
        ("fit_steps","field-prefit Adam steps"),("fit_lbfgs_iters","field-prefit L-BFGS iterations"),
        ("warmup_steps","physics warmup steps"),("steps","joint Adam steps"),("lbfgs_iters","joint L-BFGS iterations"))]
    pretty=", ".join(f"{count:,} {name}" for count,name in stages if count)
    weights=schedule.get("w",dict(data=1.,pde=100.,vol=100.,bc=100.))
    loss=", ".join(f"{k} = {v:g}" for k,v in weights.items())
    metadata["description"]=header+f"Schedule includes {pretty}. Loss weights are {loss}. "+encoded[end:].lstrip(". ")


def main(preview=False):
    cache=HERE/"cache"
    with np.load(cache/"binned.npz") as z:
        ti=np.flatnonzero(z["split"]=="test")
        ids=z["ids"][ti]; truth=z["theta"][ti]
        materials=[dict(id=int(mid),truth=theta.tolist(),chosen=p.tolist(),iota=io.tolist()) for mid,theta,p,io
                   in zip(ids,truth,z["chosen"][ti],z["iota"][ti])]
        coarse={dom:z[dom][ti] for dom in DOMAINS}
    cases=dict(zip(ids,range(len(ids))))
    bank={}; seeds={}; summaries=[]
    for domain in DOMAINS:
        for count in (1,3):
            marks={}
            for slug in ORDER:
                stem=HERE/"results"/f"{domain}__{count}__{slug}"
                if preview and not stem.with_suffix(".json").exists(): continue
                md=read(stem.with_suffix(".json"))
                format_schedule(md)
                with np.load(stem.with_suffix(".npz")) as z:
                    mids,theta,lo,hi=(z[k] for k in ("ids","theta","lo","hi"))
                    individual_times=z["elapsed_s"].tolist() if "elapsed_s" in z else None
                rows=[cases[m] for m in mids]
                expected_n=(389 if slug in BASE else 30 if slug.startswith("bo_")
                            else 300 if slug in SOLVER else 8 if slug in PILOT else 1)
                assert len(rows)==expected_n,(stem.name,len(rows),expected_n)
                assert len(set(mids))==len(rows) and theta.shape==(len(mids),8)
                assert np.isfinite(theta).all() and np.all((theta>=-1e-7)&(theta<=1.0000001))
                assert md["train_s"]>=0 and md["test_s"]>0
                assert mids.tolist()==ids[:len(mids)].tolist()
                if slug=="cnn_pinn":
                    assert md["gate_status"] in ("accepted","rejected")
                    assert md["checkpoint"]==("final_checkpoint.pt" if md["gate_status"]=="accepted" else "latest_checkpoint.pt")
                if slug in BASE or slug in SOLVER or slug in PILOT:
                    if slug!="cnn" and not slug.startswith("pinn_fine_"):
                        obs=coarse[domain][rows,:count]
                        np.testing.assert_allclose(lo,np.nanmin(obs,axis=(1,2,3)),atol=1e-6)
                        np.testing.assert_allclose(hi,np.nanmax(obs,axis=(1,2,3)),atol=1e-6)
                de,te=errors(theta,truth[rows],lo,hi)
                if md.get("warm_start"):
                    parent=marks[md["warm_start"]]
                    train=parent["training"]
                    tune=parent["tuning"]
                    init=md.get("cnn_init_s",parent["per_s"])
                else:
                    train=md["train_s"]; tune=md.get("tune_s",0.); init=0.
                local=md["test_s"]/len(rows)
                item=dict(name=label(slug),slug=slug,domain=domain,count=count,n=len(rows),meta=md,
                          family="Supervised and TTT" if slug in BASE else "Numerical optimization" if slug in SOLVER else "PINN refinement",
                          training=train,tuning=tune,stage_s=local,init_s=init,per_s=local+init,
                          individual_times=individual_times,
                          # Columns are ID, D error, t+ error, observed c bounds, then coefficients.
                          observations=[[int(mid),float(d),float(t),float(l),float(h),*x.tolist()]
                                         for mid,d,t,l,h,x in zip(mids,de,te,lo,hi,theta)])
                marks[slug]=item; bank[stem.name]=item
                summaries.append(dict(domain=domain,currents=count,method=slug,n_test=len(rows),
                                      D_median_pct=np.median(de),t_median_rmse=np.median(te),
                                      median_observed_c_span=np.median(np.minimum(hi,2)-np.maximum(lo,0)),
                                      train_s=train,validation_search_s=tune,stage_test_s=md["test_s"],
                                      pipeline_mean_s_per_material=local+init,
                                      gate_status=md.get("gate_status",""),checkpoint=md.get("checkpoint","")))
                if slug in ("mlp","fno","mlp_ttt","fno_ttt"):
                    rep=[dict(seed=0,d=float(np.median(de)),t=float(np.median(te)),train=train,test=local)]
                    for seed in (1,2):
                        rf=HERE/"results_seeds"/str(seed)/stem.name
                        if preview and not rf.with_suffix(".json").exists(): continue
                        with np.load(rf.with_suffix(".npz")) as zz:
                            np.testing.assert_array_equal(zz["ids"],mids)
                            np.testing.assert_allclose(zz["lo"],lo);np.testing.assert_allclose(zz["hi"],hi)
                            ds,ts=errors(zz["theta"],truth[rows],lo,hi)
                        cost=read(rf.with_suffix(".json"))
                        rep.append(dict(seed=seed,d=float(np.median(ds)),t=float(np.median(ts)),train=cost["train_s"],test=cost["test_s"]/len(rows)))
                    seeds[stem.name]=rep
    if not preview:
        assert len(bank)==4*len(ORDER) and len(ORDER)==36
        for slug in ORDER:
            cohort={tuple(r[0] for r in bank[f"{d}__{c}__{slug}"]["observations"]) for d in DOMAINS for c in (1,3)}
            assert len(cohort)==1
    summary=read(cache/"preparation.json")
    costs={d:read(cache/f"cnn_{d}_prep.json")["seconds"] for d in DOMAINS}
    payload=dict(runs=bank,materials=materials,order=ORDER,names={s:label(s) for s in ORDER},
                 preparation=summary,cnn_prep=costs,seeds=seeds)
    payload["derivatives"] = build_comparison(HERE, materials, bank, errors, label, preview)
    payload["equal_budget"] = build_equal_budget(HERE, materials, bank, BASE+SOLVER, PILOT, PAIRED, errors, label, preview)
    payload["fine_df"] = build_fine_df(HERE, materials, bank, errors, payload["equal_budget"], preview)
    payload["fine_cv"] = build_fine_cv(HERE, materials, bank, errors, payload["equal_budget"], preview)
    payload["fine_cv_width"] = build_width_comparison(HERE, payload, errors, preview)
    payload["fine_cv_budget"] = build_budget_comparison(HERE, payload, errors, preview)
    payload["fine_cv_300"] = build_cohort_report(HERE, payload, errors, preview)
    payload["fine_cv_w001"] = build_w001_report(HERE, payload, errors, preview)
    payload["architectures"] = [
        model for filename in ("arch_learned.json", "arch_native.json", "arch_pinn.json")
        for model in read(HERE/filename)
    ]
    payload["grid_comparison"] = build_grids(HERE, materials, bank, seeds, errors, payload["equal_budget"], preview)
    supervised = [next(m for m in payload["architectures"] if m["slug"] == s) for s in ("mlp", "fno")]
    for model in supervised:
        family = model["slug"]
        model["name"] = model_name(*GRIDS[0], family)
        payload["names"][family] = model["name"]
        for item in bank.values():
            if item["slug"] == family:
                item["name"] = model["name"]
    fine_order = []
    for width, frames in GRIDS[1:]:
        for model in supervised:
            arch = supervised_architecture(model, width, frames)
            payload["architectures"].append(arch)
            fine_order.append(arch["slug"])
            payload["names"][arch["slug"]] = arch["name"]
    payload["order"] = BASE + fine_order + SOLVER + PILOT + ["cnn_pinn"]
    diag=HERE/"learn_residual_diagnostic.json"
    if diag.exists(): payload["residuals"]=read(diag)
    revised=apply_corrected(HERE,payload,errors)
    report=HERE/("cache/report_preview.html" if preview else "Clean_Gaussian_Benchmark.html")
    write_report(payload,report)
    if not preview and revised:
        export_corrected(payload,HERE)
    elif not preview:
        with (HERE/"accuracy_cost.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    print(report, len(bank), "primary and historical runs", sum(row["n"] for row in bank.values()), "material predictions")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--preview",action="store_true")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--corrected-noisy-only", action="store_true", help="Rebuild corrected supervised scores, plots and CSVs using the published HTML, compact predictions and portable training records.")
    mode.add_argument("--native-290-only", action="store_true", help="Refresh the 290-grid cross-domain and differentiable-solver results and the master accuracy CSV.")
    p.add_argument("--jax-results", type=Path, help="Use a separately published, signed JAX archive with --native-290-only.")
    mode.add_argument("--fine-only", action="store_true", help="Refresh 290-bin derivative-free fits using the existing HTML.")
    mode.add_argument("--fine-cv-only", action="store_true", help="Refresh the 400-update c/v PINNs using the existing HTML.")
    mode.add_argument("--fine-cv-width-only", action="store_true", help="Refresh the c/v width comparison using the saved original study in the existing HTML.")
    mode.add_argument("--fine-cv-budget-only", action="store_true", help="Compare saved wide c/v PINNs at 400 and 500 updates.")
    mode.add_argument("--fine-cv-300-only", action="store_true", help="Refresh the wide 500-update PINNs on 300 held-out materials.")
    mode.add_argument("--fine-cv-w001-only", action="store_true", help="Add the four completed clean 0.01 correction-weight conditions to the 300-material PINN views.")
    args=p.parse_args()
    if args.jax_results and not args.native_290_only:
        p.error("--jax-results requires --native-290-only")
    if args.fine_cv_only or args.fine_cv_width_only or args.fine_cv_budget_only or args.fine_cv_300_only or args.fine_cv_w001_only:
        refresh_fine_cv(args.preview, width_only=args.fine_cv_width_only, budget_only=args.fine_cv_budget_only,
                        cohort_only=args.fine_cv_300_only, w001_only=args.fine_cv_w001_only)
    elif args.corrected_noisy_only:
        refresh_corrected(args.preview)
    elif args.native_290_only:
        refresh_native290(args.preview, args.jax_results)
    elif args.fine_only:
        refresh_fine(args.preview)
    else:
        main(args.preview)
