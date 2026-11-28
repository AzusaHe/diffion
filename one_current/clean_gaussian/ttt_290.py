"""Run material-specific, label-free TTT on the seed-zero 290 x 151 checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.func import functional_call, vmap

from corrected_grid_inputs import digest_file, pack
from grid40_learn import ConvMLP
from grid40_prepare import mmap_grid_field
from learn import (FNO, HERE, RATES, STEPS, alpha_V, bernstein_basis, independent,
                   reconstruct_observations, residual, save_json, score, sync)
from report import errors


OUT = HERE / "ttt_290_results"
CACHE = HERE / "cache" / "ttt_290"


def prepare_chunk(raw, common, rows, count, scales, device):
    """Build the original inverse channels and conservation fields for this batch."""
    c_np = raw[rows, :count]
    c = torch.as_tensor(c_np, device=device, dtype=torch.float32)
    mask = torch.as_tensor(common["mask"][rows, :count], device=device, dtype=torch.bool)
    tau = torch.as_tensor(common["tau"][rows, :count], device=device, dtype=torch.float32)
    current = torch.as_tensor(common["iota"][rows, :count], device=device, dtype=torch.float32)
    c, v, tau, valid, ct, cf, volume = reconstruct_observations(c, mask, tau, current)
    support = mask[..., None].expand_as(c)
    x = torch.linspace(0, 1, c.size(-1), device=device).expand(len(c), 1, c.size(-2), -1)
    features = torch.cat(((c-1) * support / scales[0,:,None,None], v * support / scales[1,:,None,None],
                          support, tau[...,None].expand_as(c)/(36000/33640),
                          current[:,:,None,None].expand_as(c)/5, x), 1)
    a, _ = alpha_V(cf)
    fields = dict(basis=bernstein_basis((cf/2).clamp(0,1)), a_cx=a*c.diff(dim=-1)*c.size(-1),
                  volume=volume[..., :-1], cf=cf, ct=ct, valid=valid, iota=current[:,:,None,None])
    bounds = np.column_stack((np.nanmin(c_np, axis=(1,2,3)), np.nanmax(c_np, axis=(1,2,3))))
    if not torch.isfinite(features).all() or not valid.flatten(1).any(1).all():
        raise ValueError("Invalid 290-grid observation fields")
    return features, fields, bounds


def training_ct_scale(raw, common, count):
    """The original RMS of the observed time derivative over training intervals."""
    numerator, denominator = 0., 0
    train = np.flatnonzero(common["split"] == "train")
    for i in range(0,len(train),32):
        rows = train[i:i+32]
        valid = common["mask"][rows,:count,1:] & common["mask"][rows,:count,:-1]
        times = common["tau"][rows,:count].astype(np.float32)
        dt = np.where(valid, np.diff(times,axis=2), np.float32(1))
        values = np.nan_to_num(raw[rows,:count], nan=1.0)
        ct = np.diff(values,axis=2) / dt[...,None]
        numerator += np.square(ct[valid]).sum(dtype=np.float64)
        denominator += int(valid.sum()) * raw.shape[-1]
    return float(np.sqrt(numerator/denominator))


def logits(model, weights, x):
    if isinstance(model, FNO):
        return independent(model, weights, x)
    return vmap(lambda p, obs: functional_call(model,p,(obs[None],))[0])(weights,x)


def adapt_batch(model, x, fields, ct_scale, rate):
    weights = {name: value.detach()[None].repeat((len(x),)+(1,)*value.ndim).requires_grad_()
               for name,value in model.named_parameters()}
    optimizer = torch.optim.AdamW(weights.values(),lr=rate,foreach=True)
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        theta = logits(model,weights,x).sigmoid()
        residual(theta,fields,ct_scale).sum().backward()
        optimizer.step()
    with torch.no_grad():
        theta = logits(model,weights,x).sigmoid()
        return theta.cpu().numpy(), residual(theta,fields,ct_scale).cpu().numpy()


def save_arrays(path, **arrays):
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp,**arrays)
    tmp.replace(path)


def run(domain, count, arch, chunk, device):
    stem = f"{domain}__{count}__{arch}"
    OUT.mkdir(exist_ok=True)
    if domain == "clean":
        archive = HERE / "cache" / "binned_290x151.npz"
        source_dir = HERE / "grid290_results" / "seed0"
        revision = "original_clean"
    else:
        archive = HERE / "cache" / "corrected_noisy_supervised/290x151/inputs.npz"
        if not archive.is_file():
            pack(290)
        source_dir = HERE / "corrected_noisy_results/grid290/seed0"
        revision = "corrected_grid_native_v1"
    with np.load(archive,allow_pickle=False) as z:
        common = {key:z[key] for key in ("ids","split","theta","chosen","iota","mask","tau")}
    raw = mmap_grid_field(archive,domain)
    with np.load(HERE / "corrected_noisy_results/material_index.npz") as index:
        for key in ("ids","split","theta","chosen","iota"):
            np.testing.assert_array_equal(common[key],index[key])
    meta = json.loads((source_dir/f"{stem}.json").read_text())
    with np.load(source_dir/f"{stem}.npz") as z:
        original = dict(z)
    leaf = HERE / f"trained_models/grid_290x151/{domain}/{count}_current/seed_0/{arch}"
    manifest = json.loads((leaf/"manifest.json").read_text())
    weight_sha = digest_file(leaf/"best.pt")
    archive_sha = digest_file(archive)
    if domain == "gaussian_noisy" and (revision != meta["dataset_revision"] or archive_sha != meta["input_sha256"]):
        raise ValueError("Corrected source differs from the input used in pretraining")
    if weight_sha != manifest["checkpoint"]["sha256"] or (meta["seed"], meta["n_space"], meta["n_time"])!=(0,290,151):
        raise ValueError("Unexpected source checkpoint")
    protocol = dict(domain=domain, dataset_revision=revision, currents=count, architecture=arch, seed=0,
                    input_sha256=archive_sha, weight_sha256=weight_sha, source_grid=[290,151],
                    steps=STEPS, candidate_rates=list(RATES), objective="FV conservation residual", chunk=chunk)
    signature = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    folder = CACHE / stem / signature[:12]
    folder.mkdir(parents=True,exist_ok=True)
    output = OUT/f"{stem}_ttt"
    if output.with_suffix(".json").is_file() and output.with_suffix(".npz").is_file():
        done = json.loads(output.with_suffix(".json").read_text())
        if done["protocol"] == protocol:
            return
        raise ValueError(f"Conflicting completed run at {output}")
    model = (FNO(count) if arch=="fno" else ConvMLP(count,290)).to(device).eval()
    model.load_state_dict(torch.load(leaf/"best.pt",weights_only=True,map_location=device))
    scales = torch.tensor(meta["input_rms"],dtype=torch.float32,device=device)
    ct_scale = training_ct_scale(raw,common,count)
    val = np.flatnonzero(common["split"]=="val")[:100]
    test = np.flatnonzero(common["split"]=="test")
    np.testing.assert_array_equal(original["ids"],common["ids"][test])
    assert (len(val),len(test))==(100,389)

    def phase(rows,rate,label):
        records = []
        for start in range(0,len(rows),chunk):
            idx = rows[start:start+chunk]
            path = folder/f"{label}_{rate:g}_{start:03d}.npz"
            if not path.exists():
                begin = perf_counter()
                x,fields,bounds = prepare_chunk(raw,common,idx,count,scales,device)
                with torch.no_grad():
                    theta0 = model(x).sigmoid()
                    initial_residual = residual(theta0,fields,ct_scale).cpu().numpy()
                if label=="test":
                    np.testing.assert_allclose(theta0.cpu().numpy(),original["theta"][start:start+len(idx)],rtol=0,atol=5e-5)
                    np.testing.assert_array_equal(bounds,np.column_stack((original["lo"],original["hi"]))[start:start+len(idx)])
                sync()
                pre_s = perf_counter()-begin
                begin = perf_counter()
                theta,final_residual = adapt_batch(model,x,fields,ct_scale,rate)
                sync()
                elapsed = perf_counter()-begin
                if not all(np.isfinite(a).all() for a in (theta, initial_residual, final_residual)):
                    raise ValueError(f"Nonfinite adaptation for {stem}/{label}/{start}")
                save_arrays(path,ids=common["ids"][idx],theta=theta,bounds=bounds,pre_s=pre_s,elapsed=elapsed,
                            initial_residual=initial_residual,final_residual=final_residual)
                del x,fields
            with np.load(path,allow_pickle=False) as record:
                np.testing.assert_array_equal(record["ids"],common["ids"][idx])
                records.append(dict(record))
            if start==0 or start+chunk>=len(rows):
                print(stem,label,rate,f"{start+len(idx)}/{len(rows)}",flush=True)
        return {key:(sum(float(r[key]) for r in records) if key in ("pre_s","elapsed") else np.concatenate([r[key] for r in records]))
                for key in records[0]}

    print(f"Adapting {stem}, chunk {chunk}, ct RMS {ct_scale:.8g}",flush=True)
    rates, tuning, prep_s = {}, 0., 0.
    for rate in RATES:
        rec = phase(val,rate,"val")
        score_data = dict(bounds=rec["bounds"],truth=torch.tensor(common["theta"][val],dtype=torch.float32))
        rates[rate]=score(rec["theta"],score_data,torch.arange(len(val)))
        tuning += rec["elapsed"]
        prep_s += rec["pre_s"]
    chosen=min(rates,key=rates.get)
    rec=phase(test,chosen,"test")
    results = dict(ids=rec["ids"], theta=rec["theta"], lo=rec["bounds"][:,0], hi=rec["bounds"][:,1],
                   theta0=original["theta"], residual_before=rec["initial_residual"],residual_after=rec["final_residual"])
    before=errors(original["theta"],common["theta"][test],results["lo"],results["hi"])
    after=errors(rec["theta"],common["theta"][test],results["lo"],results["hi"])
    summaries={}
    for n in (300,389):
        b=np.stack(before)[:,:n]; a=np.stack(after)[:,:n]
        summaries[str(n)]=dict(D_before=float(np.median(b[0])),D_after=float(np.median(a[0])),
                               t_before=float(np.median(b[1])),t_after=float(np.median(a[1])),
                               D_improved=int((a[0]<b[0]).sum()),t_improved=int((a[1]<b[1]).sum()),
                               median_paired_D_delta=float(np.median(a[0]-b[0])),median_paired_t_delta=float(np.median(a[1]-b[1])))
    save_arrays(output.with_suffix(".npz"),**results)
    info=dict(protocol=protocol, seed=0,domain=domain,currents=count,architecture=arch,input_sha256=archive_sha,
              dataset_revision=revision,source_grid=[290,151],device=torch.cuda.get_device_name(0) if device=="cuda" else "CPU",
              n_train=1402,n_val=100,n_test=len(test),parameters=meta["parameters"],train_s=meta["train_s"],
              ttt_steps=STEPS,ttt_lr=chosen,validation_score_by_rate=rates,ct_scale=ct_scale,
              validation_score="median per-material mean squared log-D error, 201 points on own observed interval",
              optimizer="AdamW, independent copy of every parameter per material", test_batch=chunk, test_repeats=1,
              tune_s=tuning,shared_train=True,test_s=rec["elapsed"],ttt_s=rec["elapsed"],base_test_s=meta["test_s"],
              validation_preprocessing_s=prep_s,test_preprocessing_s=rec["pre_s"],summary=summaries)
    save_json(output.with_suffix(".json"),info)
    print("Saved",stem,"rate",chosen,summaries["389"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",choices=("gaussian_noisy","clean"),required=True)
    parser.add_argument("--arch",choices=("fno","conv_mlp"),required=True)
    parser.add_argument("--currents",nargs="+",type=int,choices=(1,3),default=(1,3))
    parser.add_argument("--chunk",type=int,default=16)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for k in args.currents:
        run(args.domain,k,args.arch,args.chunk,args.device)
