"""Train inverse models with observed c_tau, c_x, c_xx and reconstructed v_x at 290 x 151."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from time import perf_counter

import numpy as np
import torch
from torch import nn

from corrected_grid_inputs import OUTPUT as CORRECTED, digest_file, pack
from grid40_learn import ConvMLP, write_epoch_metrics
from grid40_prepare import mmap_grid_field
from learn import BATCH, EPOCHS, FNO, HERE, WIDTH, fit, n_params, reconstruct_observations, save_json, save_pred, sync
from report import errors


RESULTS = HERE / "derivative_input_290_results"
CACHE = HERE / "cache" / "inv_deriv_290_v1"
FIELDS = ["c_tau", "c_x", "c_xx", "v_x"]
VERSION = "measured_derivatives_v1"
NX, NT = 290, 151
DOMAINS = ("gaussian_noisy", "clean")


def first_spatial(u):
    """Second-order central derivative of cell-centered data, one-sided at endpoints."""
    h = 1.0 / NX
    left = (-3*u[..., :1] + 4*u[..., 1:2] - u[..., 2:3]) / (2*h)
    right = (3*u[..., -1:] - 4*u[..., -2:-1] + u[..., -3:-2]) / (2*h)
    return torch.cat((left, (u[..., 2:] - u[..., :-2]) / (2*h), right), dim=-1)


def derivative_fields(c, v, tau, mask):
    """Derivatives use observed frames only. The time stencil supports irregular sampling."""
    interval = mask[..., 1:] & mask[..., :-1]
    dt = torch.where(interval, tau.diff(dim=-1), 1.)
    secants = c.diff(dim=-2) / dt[..., None] * interval[..., None]
    before = nn.functional.pad(secants, (0, 0, 1, 0))
    after = nn.functional.pad(secants, (0, 0, 0, 1))
    have_before = nn.functional.pad(interval, (1, 0))
    have_after = nn.functional.pad(interval, (0, 1))
    left_dt = nn.functional.pad(dt, (1, 0))
    right_dt = nn.functional.pad(dt, (0, 1))
    # At an interior time use the derivative of the local quadratic interpolant.
    wt_before = torch.where(have_after & have_before, right_dt/(left_dt+right_dt).clamp_min(1.e-20), have_before.float())
    wt_after = torch.where(have_after & have_before, left_dt/(left_dt+right_dt).clamp_min(1.e-20), have_after.float())
    ct = before*wt_before[..., None] + after*wt_after[..., None]
    # Compute spatial differences of deviations from 1 to limit float32 cancellation.
    u = c - 1.
    cxx = NX**2 * torch.cat((
        2*u[..., :1] - 5*u[..., 1:2] + 4*u[..., 2:3] - u[..., 3:4],
        u[..., 2:] - 2*u[..., 1:-1] + u[..., :-2],
        2*u[..., -1:] - 5*u[..., -2:-1] + 4*u[..., -3:-2] - u[..., -4:-3],
    ), dim=-1)
    return torch.stack((ct, first_spatial(u), cxx, first_spatial(v)), dim=1) * mask[:, None, :, :, None]


def observation_channels(concentration, tau, mask, iota):
    """Build unnormalized field channels for batches of selected observed currents."""
    c,v,tau,*_ = reconstruct_observations(concentration,mask,tau,iota)
    base = torch.stack(((c-1.)*mask[..., None],v*mask[..., None]),dim=1)
    return base,derivative_fields(c,v,tau,mask),tau


def inference_features(concentration, tau, mask, iota, metadata):
    """Construct the predictor input from a batch of raw observations and its fitted run JSON."""
    if concentration.ndim!=4 or concentration.shape[1:]!=(metadata["currents"],NT,NX):
        raise ValueError("Concentration must have shape [batch, selected currents, 151, 290]")
    if tau.shape!=concentration.shape[:-1] or mask.shape!=tau.shape or iota.shape!=tau.shape[:2]:
        raise ValueError("Observation times, masks or currents do not match the concentration array")
    raw=concentration.float()
    mask=mask.bool()
    iota=iota.float()
    base,partials,t=observation_channels(raw,tau.float(),mask,iota)
    scale=lambda key: torch.as_tensor(metadata[key],device=raw.device,dtype=raw.dtype)[None,:,:,None,None]
    fixed=[mask[...,None].expand_as(raw),t[...,None].expand_as(raw)/(36000/33640),
           (iota/5)[:,:,None,None].expand_as(raw),
           torch.linspace(0,1,NX,device=raw.device)[None,None,None,:].expand(len(raw),1,NT,NX)]
    return torch.cat([(base/scale("data_rms")).flatten(1,2),*fixed,(partials/scale("derivative_rms")).flatten(1,2)],dim=1)


class DerivativeLift(nn.Module):
    def __init__(self, original, k):
        super().__init__()
        self.original = original
        self.extra = nn.Conv2d(len(FIELDS)*k, WIDTH, 1, bias=False)
        nn.init.zeros_(self.extra.weight)

    def forward(self, x):
        split = self.original.in_channels
        return self.original(x[:, :split]) + self.extra(x[:, split:])


class DerivativeFNO(FNO):
    def __init__(self, currents):
        super().__init__(currents)
        self.lift = DerivativeLift(self.lift, currents)


class DerivativeConvMLP(ConvMLP):
    def __init__(self, currents):
        super().__init__(currents, NX)
        self.extra = nn.Conv2d(len(FIELDS), 3, 3, stride=2, padding=1, bias=False)
        nn.init.zeros_(self.extra.weight)

    def forward(self, features):
        batch, _, nt, nx = features.shape
        k = self.currents
        derivatives = features[:, 5*k+1:].reshape(batch, len(FIELDS), k, nt, nx)
        derivatives = derivatives.transpose(1, 2).reshape(batch*k, len(FIELDS), nt, nx)
        return super().forward(features, first_pass_addition=self.extra(derivatives))


def reference(domain, count, arch, seed):
    root = HERE / "grid290_results" if domain == "clean" else CORRECTED / "grid290"
    return root / f"seed{seed}" / f"{domain}__{count}__{arch}"


def get_source(domain):
    if domain == "clean":
        return HERE / "cache/binned_290x151.npz", "original_clean"
    archive = HERE / "cache/corrected_noisy_supervised/290x151/inputs.npz"
    if not archive.exists():
        archive, _ = pack(NX)
    prep = json.loads((CORRECTED / "grid290/preparation.json").read_text())
    if digest_file(archive) != prep["input_sha256"]:
        raise ValueError("Corrected source fingerprint differs from the published 290-grid FNO.")
    return archive, prep["dataset_revision"]


def make_features(domain, count):
    folder = CACHE / f"{domain}_{count}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "features.npy"
    meta_file = folder / "features.json"
    source, revision = get_source(domain)
    with np.load(source) as z, np.load(CORRECTED / "material_index.npz") as index:
        common = {key:z[key] for key in ("ids","split","iota","theta","chosen","mask","tau")}
        for key in index:
            np.testing.assert_array_equal(common[key], index[key])
    cfield = mmap_grid_field(source, domain)
    n = len(common["ids"])
    k = count
    shape = (n, 5*k+1+len(FIELDS)*k, NT, NX)
    baseline = json.loads(reference(domain,k,"fno",0).with_suffix(".json").read_text())
    baseline_scales = np.asarray(baseline["input_rms"])
    timing_hash=hashlib.sha256()
    for key in ("mask","tau"):
        timing_hash.update(np.ascontiguousarray(common[key][:,:k]).view(np.uint8))
    time_and_mask_sha256=timing_hash.hexdigest()
    source_stamp = [source.stat().st_size, source.stat().st_mtime_ns]
    identity = dict(version=VERSION,source_revision=revision,shape=list(shape),source_stamp=source_stamp,
                    baseline_scales=baseline_scales.tolist(), material_index_sha256=digest_file(CORRECTED/"material_index.npz"))
    if meta_file.exists() and path.exists() and (folder/"bounds.npy").exists():
        saved = json.loads(meta_file.read_text())
        if all(saved.get(key)==value for key,value in identity.items()) and np.load(path,mmap_mode="r").shape==shape:
            saved["time_and_mask_sha256"]=time_and_mask_sha256
            return path, saved, common
    tic = perf_counter()
    temp = path.with_suffix(".building.npy")
    tensor = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=shape)
    squares = np.zeros((len(FIELDS)+2,k),np.float64)
    points = np.zeros(k,np.int64)
    bounds = np.empty((n,2),np.float32)
    training = common["split"] == "train"
    digest = hashlib.sha256()
    for lo in range(0,n,12):
        rows = slice(lo,lo+12)
        raw = np.array(cfield[rows,:k],order="C",copy=True)
        digest.update(raw.view(np.uint8))
        bounds[rows] = np.stack((np.nanmin(raw,axis=(1,2,3)),np.nanmax(raw,axis=(1,2,3))),axis=1)
        mask = torch.from_numpy(common["mask"][rows,:k])
        iota = torch.as_tensor(common["iota"][rows,:k],dtype=torch.float32)
        tau = torch.as_tensor(common["tau"][rows,:k],dtype=torch.float32)
        base,fields,tau = observation_channels(torch.from_numpy(raw),tau,mask,iota)
        all_fields = torch.cat((base,fields),dim=1)
        selected = all_fields[training[rows]]
        squares += selected.square().sum(dim=(0,3,4),dtype=torch.float64).numpy()
        points += mask[training[rows]].sum((0,2)).numpy() * NX
        out = tensor[rows]
        out[:,:2*k] = base.flatten(1,2).numpy()
        out[:,2*k:3*k] = mask[...,None].numpy()
        out[:,3*k:4*k] = (tau/(36000/33640))[...,None].numpy()
        out[:,4*k:5*k] = (iota/5.)[:,:,None,None].numpy()
        out[:,5*k] = torch.linspace(0,1,NX).numpy()
        out[:,5*k+1:] = fields.flatten(1,2).numpy()
        if not np.isfinite(out).all():
            raise ValueError(f"Invalid features at {domain}, {count} currents, row {lo}")
    scales = np.maximum(np.sqrt(squares/points[None,:]),1.e-8).astype(np.float32)
    np.testing.assert_allclose(scales[:2],baseline_scales,rtol=5e-6,atol=5e-7)
    for lo in range(0,n,12):
        out = tensor[lo:lo+12]
        # Preserve the exact baseline train-only RMS values of the published models.
        out[:,:2*k] /= baseline_scales.astype(np.float32).reshape(1,2*k,1,1)
        out[:,5*k+1:] /= scales[2:].reshape(1,len(FIELDS)*k,1,1)
    tensor.flush()
    del out,tensor
    temp.replace(path)
    np.save(folder/"bounds.npy",bounds)
    info = dict(**identity,derivative_rms=scales[2:].tolist(),train_observation_points=points.tolist(),
                time_and_mask_sha256=time_and_mask_sha256,
                input_concentration_sha256=digest.hexdigest(),preparation_s=perf_counter()-tic)
    save_json(meta_file,info)
    return path, info, common


class FeatureRows:
    """Memory-map on CPU and move only requested rows to the GPU if GPU memory is shared."""
    def __init__(self, path, device):
        self.samples = np.load(path,mmap_mode="c")
        self.device = device

    def __getitem__(self, rows):
        return torch.from_numpy(self.samples[rows.cpu().numpy()]).to(self.device)


def score(model, data):
    idx = data["splits"]["test"]
    if idx.is_cuda:
        torch.cuda.empty_cache()
    x = data["feat"][idx]
    return timed_predictions(model,x)


def timed_predictions(model,x):
    with torch.inference_mode():
        model.eval()
        model(x[:32])
        sync()
        tic = perf_counter()
        for _ in range(10):
            pred = torch.cat([model(batch).sigmoid() for batch in x.split(128)])
        sync()
        elapsed = (perf_counter()-tic)/10
    return pred.cpu().numpy(), elapsed


def train_one(domain, count, arch, seed, data, info):
    out = RESULTS / f"seed{seed}" / f"{domain}__{count}__{arch}"
    out.parent.mkdir(parents=True,exist_ok=True)
    checkpoint = RESULTS / "checkpoints" / f"seed{seed}" / out.name
    checkpoint.mkdir(parents=True,exist_ok=True)
    controls = reference(domain,count,arch,seed)
    baseline = json.loads(controls.with_suffix(".json").read_text())
    with np.load(controls.with_suffix(".npz")) as z:
        saved = {key:z[key] for key in ("ids","theta","lo","hi")}
    idx = data["splits"]["test"]
    test = idx.cpu().numpy()
    bounds = data["bounds"][test]
    np.testing.assert_array_equal(data["ids"][test], saved["ids"])
    np.testing.assert_array_equal(bounds, np.stack((saved["lo"],saved["hi"]),axis=-1))
    signature = dict(feature_version=VERSION, source_sha256=info["input_concentration_sha256"], dataset_revision=info["source_revision"],
                     time_and_mask_sha256=info["time_and_mask_sha256"],
                     baseline_prediction_sha256=digest_file(controls.with_suffix(".npz")),seed=seed,domain=domain,currents=count,architecture=arch)
    if out.with_suffix(".json").exists():
        old = json.loads(out.with_suffix(".json").read_text())
        if any(old.get(key)!=val for key,val in signature.items()) or not (checkpoint/"epoch_metrics.csv").exists():
            raise ValueError(f"Existing run provenance mismatch for {out}")
        with np.load(out.with_suffix(".npz")) as z:
            np.testing.assert_array_equal(z["ids"],saved["ids"])
            if z["theta"].shape!=(389,8) or not np.isfinite(z["theta"]).all() or digest_file(checkpoint/"best.pt")!=old["weight_sha256"]:
                raise ValueError(f"Invalid saved fit {out}")
        return
    if data["input_transfer_mode"]=="device_resident":
        data["feat"]=torch.from_numpy(data["input_bank"].samples).to(data["truth"].device)
    torch.manual_seed(seed)
    model = (DerivativeFNO(count) if arch=="fno" else DerivativeConvMLP(count)).to(data["truth"].device)
    total = n_params(model)
    extra = WIDTH*len(FIELDS)*count if arch=="fno" else 3*len(FIELDS)*9
    if total != baseline["parameters"] + extra:
        raise ValueError(f"Unexpected parameter count for {out}: {total}")
    staging=CACHE/"epoch_states"/f"seed{seed}"
    staging.mkdir(parents=True,exist_ok=True)
    snapshots=staging/f"{out.name}.pt"
    signature_path=snapshots.with_suffix(".json")
    finished = signature_path.exists() and snapshots.exists() and (checkpoint/"training.json").exists() and (checkpoint/"best.pt").exists()
    if finished:
        if json.loads(signature_path.read_text())!=signature:
            raise ValueError(f"Saved epoch-state provenance differs for {out}")
        states = torch.load(snapshots,map_location="cpu",weights_only=True)
        history = json.loads((checkpoint/"training.json").read_text())
    else:
        print("Training",out.name,"seed",seed,flush=True)
        states = []
        def snapshot(current):
            states.append({key:v.detach().cpu().clone() for key,v in current.state_dict().items()})
        history = fit(model,data,checkpoint,EPOCHS,seed,on_epoch_end=snapshot)
        temp=snapshots.with_suffix(".tmp")
        torch.save(states,temp)
        temp.replace(snapshots)
        save_json(signature_path,signature)
    if data["truth"].is_cuda:
        torch.cuda.empty_cache()
    tic = perf_counter()
    write_epoch_metrics(model,data,states,history,checkpoint)
    diagnostics = perf_counter()-tic
    del states
    model.load_state_dict(torch.load(checkpoint/"best.pt",weights_only=True,map_location=data["truth"].device))
    # The timing trial only needs held-out rows. Release the full training grid
    # before loading that subset, especially when PINNs share this GPU.
    data["feat"]=data["input_bank"]
    theta,elapsed = score(model,data)
    save_pred(out.with_suffix(".npz"),data,idx,theta)
    truth = data["truth"][idx].cpu().numpy()
    # Preserve exact float64 labels from the benchmark when scoring property curves.
    with np.load(CORRECTED/"material_index.npz") as index:
        np.testing.assert_array_equal(index["theta"][test].astype(np.float32),truth)
        truth = index["theta"][test]
    before = errors(saved["theta"],truth,saved["lo"],saved["hi"])
    after = errors(theta,truth,saved["lo"],saved["hi"])
    center = errors(np.full_like(truth,.5),truth,saved["lo"],saved["hi"])
    metrics = {}
    for n in (300,389):
        metrics[str(n)] = {
            name:{metric:float(np.median(field[:n])) for metric,field in zip(("D_median_pct","t_median_rmse"),values)}
            for name,values in (("baseline",before),("derivative",after),("center",center),("paired_change",np.asarray(after)-np.asarray(before)))}
    save_json(out.with_suffix(".json"),dict(**signature, source_grid=[NX,NT], features=FIELDS,
              baseline=controls.relative_to(HERE).as_posix(), data_rms=info["baseline_scales"],
              derivative_rms=info["derivative_rms"], derivative_scaling="Per-current RMS over training observations only",
              input_transfer_mode=data["input_transfer_mode"],feature_preparation_s=info["preparation_s"],
              input_channels=(5+len(FIELDS))*count+1, cpu_threads=torch.get_num_threads(),
              shuffled_batch_seed=seed+1, precision="float32; TF32 off", source_index=info["material_index_sha256"],
              n_train=1402,n_val=156,n_test=len(test),epochs=EPOCHS,batch_size=BATCH,updates=2200,
              parameters=total,additional_parameters=extra, device=torch.cuda.get_device_name(data["truth"].device) if data["truth"].is_cuda else "CPU",
              optimizer=baseline["optimizer"],learning_rate=baseline["learning_rate"],weight_decay=baseline["weight_decay"],
              scheduler=baseline["scheduler"],best_epoch=int(np.argmin(history["epoch_val_mse"]))+1,
              best_val_coef_mse=history["best_val_coef_mse"],train_s=history["train_s"],test_s=elapsed,
              epoch_evaluation_s=diagnostics, test_batch=128,test_repeats=10, property_metrics=metrics,
              checkpoint=checkpoint.relative_to(HERE).as_posix(),weight_sha256=digest_file(checkpoint/"best.pt")))
    snapshots.unlink()
    signature_path.unlink()
    print("Completed",out.name,"seed",seed,flush=True)


def train(domain,count,arches,seeds,device,stream,prepare_only):
    path,info,common=make_features(domain,count)
    if prepare_only:
        print("Verified features",path,flush=True)
        return
    if not stream and str(device).startswith("cuda"):
        # Preserve workspace for training FFTs, validation and concurrent PINNs.
        gpu_index=torch.device(device).index
        gpu_index=torch.cuda.current_device() if gpu_index is None else gpu_index
        free_bytes,_=torch.cuda.mem_get_info(gpu_index)
        # Under WDDM, the runtime can expose more headroom than physical video RAM.
        # Match the physical device by UUID when several adapters are present.
        smi=shutil.which("nvidia-smi")
        if smi:
            report=subprocess.run([smi,"--query-gpu=uuid,memory.free","--format=csv,noheader,nounits"],
                                  capture_output=True,text=True,check=False)
            devices=[line.split(",") for line in report.stdout.strip().splitlines() if "," in line]
            uuid=str(getattr(torch.cuda.get_device_properties(gpu_index),"uuid","")).lower()
            for key,available in devices:
                if (len(devices)==1 or key.strip().lower()==uuid) and available.strip().isdigit():
                    free_bytes=min(free_bytes,int(available.strip()) << 20)
        feature_bytes=np.prod(info["shape"],dtype=np.int64)*np.dtype(np.float32).itemsize
        if free_bytes < feature_bytes + (10 << 30):
            stream=True
            print("Streaming features to retain CUDA workspace",flush=True)
    bank=FeatureRows(path,device)
    data=dict(feat=bank,input_bank=bank,scales=info["baseline_scales"],input_transfer_mode="batch_streamed" if stream else "device_resident",
              truth=torch.as_tensor(common["theta"],dtype=torch.float32,device=device),
              bounds=np.load(path.parent/"bounds.npy"),ids=common["ids"],
              splits={s:torch.as_tensor(np.flatnonzero(common["split"]==s),device=device) for s in ("train","val","test")})
    for seed in seeds:
        for arch in arches:
            train_one(domain,count,arch,seed,data,info)


def aggregate():
    """Export aligned summaries for the PINN cohort and the full supervised test split."""
    rows = []
    for domain in DOMAINS:
        for count in (1,3):
            for seed in range(3):
                for arch in ("fno","conv_mlp"):
                    path=RESULTS/f"seed{seed}"/f"{domain}__{count}__{arch}.json"
                    md=json.loads(path.read_text())
                    original=json.loads(reference(domain,count,arch,seed).with_suffix(".json").read_text())
                    for n,values in md["property_metrics"].items():
                        row={key:md[key] for key in ("domain","currents","seed","architecture","parameters",
                            "additional_parameters","input_transfer_mode","feature_preparation_s","train_s","test_s","epoch_evaluation_s")}
                        row.update(n_materials=int(n),inference_s_per_material=md["test_s"]/md["n_test"],
                                   baseline_train_s=original["train_s"],baseline_parameters=original["parameters"])
                        for key in ("test_s_at_fit","baseline_test_s_at_fit","baseline_test_s_same_protocol","inference_timing_protocol"):
                            row[key]=md.get(key,"")
                        for variant,metrics in values.items():
                            for metric,median in metrics.items():
                                row[f"{variant}_{metric}"]=median
                        rows.append(row)
    path=RESULTS/"accuracy_cost.csv"
    temp=path.with_suffix(".tmp")
    with temp.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def time_eval_pairs(device):
    """Measure both saved models back-to-back with only their test data resident."""
    for domain in DOMAINS:
        for k in (1,3):
            path,info,common=make_features(domain,k)
            idx=torch.as_tensor(np.flatnonzero(common["split"]=="test"))
            bank=FeatureRows(path,device)
            heldout=bank[idx]
            original=heldout[:,:5*k+1].contiguous()
            for seed in range(3):
                for arch in ("fno","conv_mlp"):
                    result=RESULTS/f"seed{seed}"/f"{domain}__{k}__{arch}"
                    metadata=json.loads(result.with_suffix(".json").read_text())
                    baseline=reference(domain,k,arch,seed)
                    baseline_meta=json.loads(baseline.with_suffix(".json").read_text())
                    base_path=HERE/"trained_models"/"grid_290x151"/domain/f"{k}_current"/f"seed_{seed}"/arch/"best.pt"
                    new_path=HERE/metadata["checkpoint"]/"best.pt"
                    if digest_file(new_path)!=metadata["weight_sha256"] or info["input_concentration_sha256"]!=metadata["source_sha256"]:
                        raise ValueError(f"Changed weights or observations for {result}")
                    if metadata.get("inference_timing_protocol")=="paired_heldout_only_v1":
                        continue
                    durations={}
                    # Alternate order across seeds to balance transient contention.
                    variants=("baseline","derivative") if seed%2==0 else ("derivative","baseline")
                    for which in variants:
                        if which=="derivative":
                            model=DerivativeFNO(k) if arch=="fno" else DerivativeConvMLP(k)
                            weights,inp,reference_path=new_path,heldout,result
                        else:
                            model=FNO(k) if arch=="fno" else ConvMLP(k,NX)
                            weights,inp,reference_path=base_path,original,baseline
                        model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
                        model.to(device)
                        pred,durations[which]=timed_predictions(model,inp)
                        with np.load(reference_path.with_suffix(".npz")) as old:
                            np.testing.assert_array_equal(old["ids"],common["ids"][idx.numpy()])
                            np.testing.assert_allclose(pred,old["theta"],rtol=0,atol=5e-5)
                        del model,inp
                    metadata.update(test_s_at_fit=metadata["test_s"],test_s=durations["derivative"],
                            baseline_test_s_at_fit=baseline_meta["test_s"],baseline_test_s_same_protocol=durations["baseline"],
                            inference_timing_protocol="paired_heldout_only_v1",test_repeats=10,test_batch=128)
                    save_json(result.with_suffix(".json"),metadata)
                    print("Timed",domain,k,arch,seed,durations,flush=True)
            del heldout,original


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domains",nargs="+",choices=DOMAINS,default=DOMAINS)
    parser.add_argument("--currents",nargs="+",type=int,choices=(1,3),default=[1,3])
    parser.add_argument("--seeds",nargs="+",type=int,choices=(0,1,2),default=[0,1,2])
    parser.add_argument("--arch",nargs="+",choices=("fno","conv_mlp"),default=["fno","conv_mlp"])
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--aggregate",action="store_true",help="Build the 48-row cohort and full-split summary after all 24 fits.")
    parser.add_argument("--time-eval-pairs",action="store_true",help="Time all 24 completed pairs from test-only inputs and regenerate their summary.")
    parser.add_argument("--stream",action="store_true",help="Transfer features in batches instead of keeping them all on the GPU.")
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if args.time_eval_pairs:
        time_eval_pairs(args.device)
        aggregate()
    elif args.aggregate:
        aggregate()
    else:
        for d in args.domains:
            for k in args.currents:
                train(d,k,args.arch,args.seeds,args.device,args.stream,args.prepare_only)
