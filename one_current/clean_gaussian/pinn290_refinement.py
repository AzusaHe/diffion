"""Matched clean and corrected-noise PINN refinements on the original 300-material cohort."""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from itertools import product

import numpy as np
import torch

from . import fine_cv_pinn as cv
from .fine_df_data import write_json, write_npz
from .pinn_benchmark import statistics
from .prepare import CACHE, DATA, HERE
from one_current.pinn_runs.single_fit_graph import SingleFitGraphCache


RESULTS = HERE / "pinn290_refinement_results"
CHECKPOINTS = CACHE / "pinn290_refinement"
INDEX = HERE / "corrected_noisy_results" / "material_index.npz"
DOMAINS = ("clean", "gaussian_noisy")
STARTS = ("center", "fno", "fno_ttt", "fno_derivatives")
METHODS = ("standard", "correction_w001", "correction_w1", "correction_w100")
WIDTHS = cv.DOUBLE_WIDTHS


@lru_cache(maxsize=None)
def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def cohort():
    with np.load(INDEX) as z:
        test = np.flatnonzero(z["split"] == "test")
        if len(test) != 389:
            raise ValueError("Unexpected test cohort")
        return {key: z[key][test] for key in ("ids", "chosen", "iota", "theta")}


@lru_cache(maxsize=2)
def source_files(domain):
    folder = DATA / ("clean" if domain == "clean" else "Corrected_noisy_data/290_151_noised")
    all_files = list(folder.glob("*/samples/material_*.npz"))
    files = {int(p.stem[9:]): p for p in all_files}
    if len(files) != len(all_files) or set(files) != set(range(2000)):
        raise ValueError(f"Unexpected source inventory at {folder}")
    return files


@lru_cache(maxsize=8)
def observation(row, domain, count):
    index = cohort()
    mid = int(index["ids"][row])
    js = index["chosen"][row, :count]
    path = source_files(domain)[mid]
    with np.load(path) as z:
        np.testing.assert_array_equal(z["material_sample_id"], mid)
        ions = z["iota"][js]
        np.testing.assert_array_equal(ions, index["iota"][row, :count])
        np.testing.assert_array_equal(np.r_[z["D_coefficients_01"], z["t_plus_coefficients_01"]], index["theta"][row])
        valid = z["valid_time_mask"][js]
        times = np.tile(z["tau"], (count, 1))
        raw = z["concentration_nd"][js]
        nx = raw.shape[-1]
        np.testing.assert_allclose(z["x_cells_nd"],(np.arange(nx)+.5)/nx,rtol=0.,atol=1.e-12)
        np.testing.assert_allclose(z["x_faces_nd"],np.linspace(0.,1.,nx+1),rtol=0.,atol=1.e-12)
        if len(z["tau"])!=151 or not np.all(np.diff(z["tau"])>0):
            raise ValueError("Invalid observation times")
        if domain == "gaussian_noisy":
            np.testing.assert_array_equal(z["noise_seed"], [20261124,290,mid])
            if raw.shape != (count,151,290):
                raise ValueError("Expected native corrected 290 x 151 data")
            observed = raw.astype(np.float64)
        else:
            if raw.shape != (count,151,1160):
                raise ValueError("Expected the archived clean source grid")
            observed = np.full((count,151,290), np.nan)
            observed[valid] = raw[valid].reshape(-1,290,4).mean(axis=-1,dtype=np.float64)
    if not np.array_equal(np.isfinite(observed),np.broadcast_to(valid[...,None],observed.shape)):
        raise ValueError("Observed mask differs from the raw source")
    n = int(valid.sum(axis=-1).max())
    observed = observed[:, :n]
    stats = statistics(observed, ions, times[:, :n])
    if not np.array_equal(stats["vmask"],np.broadcast_to(valid[:,:n,None],observed.shape)):
        raise ValueError(f"Reconstructed velocity mask differs for material {mid}")
    return observed, ions, js, stats


@lru_cache(maxsize=None)
def initializer(domain, count, start):
    ids = cohort()["ids"]
    if start == "center":
        return np.full((len(ids), 8), .5), "center", "center"
    if start == "fno":
        folder = HERE / ("grid290_results" if domain == "clean" else "corrected_noisy_results/grid290") / "seed0"
        stem = folder / f"{domain}__{count}__fno"
    elif start == "fno_ttt":
        stem = HERE / "ttt_290_results" / f"{domain}__{count}__fno_ttt"
    else:
        stem = HERE / "derivative_input_290_results" / "seed0" / f"{domain}__{count}__fno"
    meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    if (meta["domain"],meta["currents"],meta["seed"],meta["architecture"]) != (domain,count,0,"fno"):
        raise ValueError(f"Inconsistent FNO initializer: {stem}")
    grid = meta.get("source_grid", [meta.get("n_space"),meta.get("n_time")])
    if grid != [290,151] or (start=="fno_ttt" and meta["ttt_steps"]!=150):
        raise ValueError(f"Unexpected initializer grid or adaptation budget: {stem}")
    if domain=="gaussian_noisy" and meta["dataset_revision"]!="corrected_grid_native_v1":
        raise ValueError(f"Superseded FNO initializer: {stem}")
    if start=="fno_derivatives" and (meta.get("feature_version")!="measured_derivatives_v1" or
            meta.get("features")!=["c_tau","c_x","c_xx","v_x"]):
        raise ValueError(f"Unexpected derivative input features: {stem}")
    archive = stem.with_suffix(".npz")
    with np.load(archive) as z:
        np.testing.assert_array_equal(z["ids"],ids)
        theta = z["theta"].astype(np.float64)
    if theta.shape != (len(ids),8) or not np.isfinite(theta).all() or np.any((theta<0)|(theta>1)):
        raise ValueError(f"Invalid initial property coefficients at {archive}")
    return np.clip(theta,1.e-5,1.-1.e-5), archive.relative_to(HERE).as_posix(), file_hash(archive)


def anchors_on_observed_c(theta, reference, lo, hi):
    u = np.linspace(max(0.,lo)/2.,min(2.,hi)/2.,301)
    basis = np.stack(((1-u)**3,3*u*(1-u)**2,3*u**2*(1-u),u**3),axis=-1)
    def curves(p):
        return 20.**(basis @ p[:4]), -.25+1.25*(basis @ p[4:])
    d,t = curves(np.asarray(theta))
    dr,tr = curves(np.asarray(reference))
    return (np.linalg.norm(d-dr)/max(np.linalg.norm(dr),1.e-8),
            np.linalg.norm(t-tr)/max(np.linalg.norm(tr),1.e-8))


def context(domain, count, start, anchor, reference):
    theta, initial_path, initial_hash = initializer(domain,count,start)
    ref_label = start if reference == "start" or anchor == 0 else reference
    ref, ref_path, ref_hash = initializer(domain,count,ref_label)
    suffix = f"anchor{anchor}" + (f"_ref_{reference}" if anchor and reference != "start" else "")
    meta = dict(domain=domain,currents=count,start=start,start_path=initial_path,
                start_sha256=initial_hash,source_grid=[290,151],index_sha256=file_hash(INDEX),
                dataset_revision=("original_clean" if domain == "clean" else "corrected_grid_native_v1"),
                anchor_weight=anchor,anchor_reference=ref_label,anchor_reference_path=ref_path,
                anchor_reference_sha256=ref_hash,anchor_points=301,
                reference_policy=reference if anchor else "start",total_updates=500)
    return theta, ref, suffix, meta


def checkpoint(domain,count,start,suffix,mid):
    return CHECKPOINTS / f"{domain}_{count}_{start}_{suffix}" / f"{mid:06d}.pt"


@lru_cache(maxsize=8)
def read_legacy(method, count):
    folder = HERE / ("fine_cv_correction_w001_results" if method=="correction_w001" else "fine_cv_double_500_300_results")
    path = folder / f"clean__{count}__{method}_center.npz"
    if not path.exists():
        return None
    with np.load(path) as z:
        arrays = dict(z)
    np.testing.assert_array_equal(arrays["ids"],cohort()["ids"][:300])
    np.testing.assert_array_equal(arrays["current_indices"],cohort()["chosen"][:300,:count])
    np.testing.assert_array_equal(arrays["theta0"],np.full((300,8),.5))
    np.testing.assert_array_equal(arrays["total_updates"],np.full(300,500))
    return path, arrays


def make_row(pack, method):
    standard = method=="standard"
    base = pack["standard"] if standard else pack["base"]
    zero = base["shots"][0]
    middle = base["shots"][375]
    final = pack[method]["shots"][500 if standard else 125]
    cv.verify_networks(final["params"],WIDTHS)
    s1,s2 = base["stage1_s"],pack[method]["stage2_s"]
    return dict(ids=pack["id"],current_indices=pack["current_indices"],valid_frames=pack["n_valid"],
                theta0=pack["theta0"],theta=final["theta"],theta375=middle["theta"],lo=pack["lo"],hi=pack["hi"],
                c_rmse=final["c"],v_rmse=final["v"],c_rmse0=zero["c"],v_rmse0=zero["v"],
                c_rmse375=middle["c"],v_rmse375=middle["v"],c_rel_rmse=final["c"]/pack["mean_c"],
                v_rel_rmse=final["v"]/pack["vscale"],stage1_s=s1,stage2_s=s2,elapsed_s=s1+s2,
                total_updates=500,base375_hash=cv.digest(middle["params"]),
                correction_initial_hash="" if standard else pack[method]["initial_hash"],
                correction_setup_s=0. if standard else pack["base"]["setup_s"])


def clean_control(method,domain,count,start,anchor,size):
    if domain=="clean" and start=="center" and anchor==0 and size==300:
        return read_legacy(method,count)
    return None


def training_settings(method):
    standard = method=="standard"
    weight = {"standard":None,"correction_w001":.01,"correction_w1":1.,"correction_w100":100.}[method]
    joint = dict(lr=.001,material_lr_multiplier=.1,data=1.,vdata=1.,pde=100.,vol=100.,bc=100.)
    stages = {"joint":joint} if standard else dict(
        field_prefit=dict(lr=.001,material_frozen=True,data=1.,vdata=1.,pde=0.,vol=0.,bc=0.),
        joint=dict(lr=.0001,material_lr_multiplier=10.,data=.01,vdata=1.,pde=1.,vol=1.,bc=1.),
        correction=dict(lr=.001,material_lr_multiplier=1.,data=weight,vdata=1.,pde=1.,vol=1.,bc=1.,
                        frozen=["c","v","ms"]))
    return dict(field_widths=[3,*WIDTHS,1],per_layer_parameters=cv.layer_counts(WIDTHS),
                per_field_parameters=4546,base_nn_parameters=9092,correction_nn_parameters=0 if standard else 9092,
                total_nn_parameters=9092 if standard else 18184,material_logits=8,
                total_parameters_including_material=9100 if standard else 18192,
                trainable_parameters=9100,trainable_parameters_per_stage=(
                    {"joint":9100} if standard else {"field_prefit":9092,"joint":9100,"correction":9100}),
                nonlinearities=dict(base=["tanh","tanh","tanh","linear"],
                                    **({} if standard else {"correction":["sine","tanh","tanh","linear"]})),
                correction_data_weight=weight,adam=dict(betas=[.9,.999],eps=1.e-8,
                    weight_decay=0.,lr_schedule="One cosine schedule per stage, nominal minimum 1% of initial lr."),
                step_settings=stages,draw_seed=0,field_initialization_seed="Material ID",
                residual_points_per_current=64,gauss_points_per_bin=2,
                observable="Measured concentration and separately reconstructed velocity for each current.")


def refresh_training_settings():
    for path in RESULTS.glob("*__*.json"):
        info = json.loads(path.read_text(encoding="utf-8"))
        full = dict(info,**training_settings(info["method"]))
        if full != info:
            write_json(path,full)


def publish(domain,count,start,anchor,reference,methods,destination,cohort_size):
    z0,prior,suffix,meta = context(domain,count,start,anchor,reference)
    ids = cohort()["ids"][:cohort_size]
    archived = {m:clean_control(m,domain,count,start,anchor,cohort_size) for m in methods}
    fitted = [m for m in methods if archived[m] is None]
    out = {m:[] for m in methods}
    bounds = []
    for row,mid in enumerate(ids):
        fields = observation(row,domain,count)[0]
        bounds.append([np.nanmin(fields),np.nanmax(fields)])
        if fitted:
            path = checkpoint(domain,count,start,suffix,mid)
            pack = torch.load(path,map_location="cpu",weights_only=True)
            provenance = dict(meta,source_file_sha256=file_hash(source_files(domain)[mid]))
            if pack["provenance"] != provenance:
                raise ValueError(f"Source differs from checkpoint {path}")
            for method in fitted:
                out[method].append(make_row(pack,method))
    for method in methods:
        if archived[method] is not None:
            filename, values = archived[method]
            arr = dict(values)
            if "shared_stage1_s" in arr:
                # The original 0.01 export charged correction setup to stage 1.
                # Keep total time and charge it to stage 2 for all three branches.
                arr["stage1_s"] = arr["shared_stage1_s"]
                arr["stage2_s"] = arr["stage2_s"] + arr["correction_setup_s"]
                np.testing.assert_allclose(arr["elapsed_s"],arr["stage1_s"]+arr["stage2_s"],rtol=1.e-12)
            archive = dict(reused_clean_result=filename.relative_to(HERE).as_posix(),reused_sha256=file_hash(filename))
        else:
            arr = {key:np.array([r[key] for r in out[method]]) for key in out[method][0]}
            archive = {}
        np.testing.assert_array_equal(np.column_stack((arr["lo"],arr["hi"])),bounds)
        np.testing.assert_array_equal(arr["ids"],ids)
        np.testing.assert_array_equal(arr["theta0"],z0[:cohort_size])
        np.testing.assert_array_equal(arr["current_indices"],cohort()["chosen"][:cohort_size,:count])
        for key in ("theta","theta375","c_rmse","v_rmse","elapsed_s","stage1_s","stage2_s"):
            if not np.isfinite(arr[key]).all():
                raise ValueError(f"Nonfinite {key} for {method}")
        ref = prior[:cohort_size]
        drift = [anchors_on_observed_c(z,r,lo,hi) for z,r,(lo,hi) in zip(arr["theta"],ref,bounds)]
        arr.update(theta_true=cohort()["theta"][:cohort_size],anchor_theta=ref,
                   anchor_d_relative_l2=np.array(drift)[:,0],anchor_t_relative_l2=np.array(drift)[:,1])
        stem = destination / f"{domain}__{count}__{method}__{start}__{suffix}"
        write_npz(stem.with_suffix(".npz"),**arr)
        info = dict(meta,**archive,method=method,n_test=len(ids),test_s=float(arr["elapsed_s"].sum()),
                    stage1_s=float(arr["stage1_s"].sum()),stage2_s=float(arr["stage2_s"].sum()),
                    stages=({"joint":500} if method=="standard" else {"field_prefit":236,"joint":139,"correction":125}),
                    dtype="float32",device="cuda",torch=str(torch.__version__),cuda=torch.version.cuda,
                    warm_start_ttt_updates=150 if start=="fno_ttt" else 0,
                    anchor_loss="Mean of unsquared relative D and t+ curve L2 distances on 301 observed c points.",
                    **training_settings(method))
        write_json(stem.with_suffix(".json"),info)
        print(f"Published {stem.name} ({len(ids)} materials)",flush=True)


def run(args):
    size = args.limit
    destination = RESULTS if size==300 else CACHE / "pinn290_smoke" / str(size)
    destination.mkdir(parents=True,exist_ok=True)
    os.environ["DIFFION_PINN_GRAPHS"] = "1"
    torch.set_num_threads(2)
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("Production PINN fitting requires CUDA")
    cases = list(product(args.starts,args.anchors))
    configs = {(s,a):context(args.domain,args.currents,s,a,args.anchor_reference) for s,a in cases}
    # Process equal observation shapes together. Every material has its own field
    # seed, optimizer state and residual seed; scheduling does not change its fit.
    with np.load(HERE / "fine_df_results" / "cohort.npz") as old:
        np.testing.assert_array_equal(old["ids"],cohort()["ids"][:300])
        frames = old["valid_frames"][:size,:args.currents].max(axis=1)
    graphs = SingleFitGraphCache(max_graphs=6)
    for position,row in enumerate(np.argsort(frames,kind="stable"),1):
        mid = int(cohort()["ids"][row])
        for start,anchor in cases:
            fitted = [m for m in args.methods if clean_control(m,args.domain,args.currents,start,anchor,size) is None]
            if not fitted:
                continue
            z0,prior,suffix,meta = configs[start,anchor]
            path = checkpoint(args.domain,args.currents,start,suffix,mid)
            path.parent.mkdir(parents=True,exist_ok=True)
            provenance = dict(meta,source_file_sha256=file_hash(source_files(args.domain)[mid]))
            cv.fit_observation(int(mid),args.domain,args.currents,start,path,z0[row],WIDTHS,500,graphs,
                               lambda: observation(row,args.domain,args.currents),methods=fitted,
                               provenance=provenance,anchor_weight=anchor,anchor_theta=prior[row])
        if position%10==0:
            print(f"{args.domain} {args.currents} {position}/{size} materials complete",flush=True)
    for start,anchor in cases:
        publish(args.domain,args.currents,start,anchor,args.anchor_reference,args.methods,destination,size)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",choices=DOMAINS,required=True)
    parser.add_argument("--currents",type=int,choices=(1,3),required=True)
    parser.add_argument("--starts",nargs="+",choices=STARTS,required=True)
    parser.add_argument("--anchors",nargs="+",type=int,choices=(0,1),default=[0])
    parser.add_argument("--anchor-reference",choices=("start","fno","fno_ttt","fno_derivatives"),default="start")
    parser.add_argument("--methods",nargs="+",choices=METHODS,default=METHODS)
    parser.add_argument("--limit",type=int,choices=range(1,301),default=300,metavar="N")
    run(parser.parse_args())
