"""Train the coefficient heads on their reconstructed observed-range transport curves."""
import argparse
import copy
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from corrected_grid_inputs import digest_file
from grid40_learn import ConvMLP, prepare_supervised
from grid40_prepare import mmap_grid_field
from learn import BATCH, EPOCHS, FNO, HERE, bernstein_basis, n_params, save_json, sync


OUT = HERE / "curve_loss_290_results"
OBJECTIVE = "observed_curve_D_relative_L2_squared_plus_t_MSE_v1"
N_POINTS = 301
HISTORY = ("epoch", "train_loss", "train_D_relative_L2_squared", "train_t_MSE",
           "val_loss", "val_D_relative_L2_squared", "val_t_MSE")


def properties(theta, basis):
    # D in units of 1e-12 m^2/s. This constant cancels from the relative error.
    d = ((basis * theta[:, None, :4]).sum(-1) * math.log(20)).exp()
    t = (basis * theta[:, None, 4:]).sum(-1) * 1.25 - .25
    return d, t


def targets(data):
    theta = data["truth"]
    bounds = torch.as_tensor(data["bounds"], device=theta.device, dtype=theta.dtype)
    lo, hi = bounds[:, :1].clamp_min(0), bounds[:, 1:].clamp_max(2)
    if not torch.all(hi > lo):
        raise ValueError("No concentration interval inside the material property domain")
    points = torch.linspace(0, 1, N_POINTS, device=theta.device, dtype=theta.dtype)
    basis = bernstein_basis((lo + (hi-lo)*points)/2)
    d, t = properties(theta, basis)
    return basis, d, t, d.square().sum(-1)


def components(theta, rows, target):
    basis, d_true, t_true, d_norm = target
    d, t = properties(theta, basis[rows])
    d_error = (d-d_true[rows]).square().sum(-1)/d_norm[rows]
    t_error = (t-t_true[rows]).square().mean(-1)
    return torch.stack((d_error.mean(), t_error.mean()))


def write_torch(path, payload):
    tmp = path.with_suffix(".partial")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_history(folder, history):
    tmp = folder / "epochs.partial"
    with tmp.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(HISTORY)
        writer.writerows(history)
    tmp.replace(folder / "epochs.csv")


def fit(model, data, target, seed, folder, fingerprint):
    tr, va = (data["splits"][key] for key in ("train","val"))
    feat = data["feat"]
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=math.ceil(len(tr)/BATCH)*EPOCHS)
    rng = torch.Generator().manual_seed(seed + 1)
    history, best, best_state, accumulated = [], math.inf, None, 0.
    recovery = folder / "resume.pt"
    if recovery.exists():
        state = torch.load(recovery, map_location="cpu")
        if state["fingerprint"] != fingerprint:
            raise ValueError(f"Incompatible recovery file at {recovery}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        rng.set_state(state["rng"])
        history, best, best_state, accumulated = (state[k] for k in ("history","best","best_state","seconds"))
        del state
    best_epoch = min(history, key=lambda row: row[4])[0] if history else 0
    sync()
    start = perf_counter()
    for epoch in range(len(history)+1, EPOCHS+1):
        total = torch.zeros(2, device=feat.device)
        order = tr[torch.randperm(len(tr), generator=rng).to(tr.device)]
        for batch in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            terms = components(model(feat[batch]).sigmoid(), batch, target)
            terms.sum().backward()
            opt.step()
            sched.step()
            total += len(batch)*terms.detach()
        with torch.no_grad():
            v = components(model(feat[va]).sigmoid(), va, target)
            train_terms = (total / len(tr)).tolist()
            val_terms = v.tolist()
            val = float(v.sum())
        row = [epoch, sum(train_terms), *train_terms, val, *val_terms]
        if not all(np.isfinite(row)):
            raise RuntimeError(f"Nonfinite losses at epoch {epoch}")
        history.append(row)
        if val < best:
            best, best_epoch = val, epoch
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1:
            elapsed = accumulated + perf_counter()-start
            save_history(folder, history)
            write_torch(recovery, dict(fingerprint=fingerprint, model=model.state_dict(),
                opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.get_state(), best=best,
                best_state=best_state, seconds=elapsed, history=history))
            print(folder.as_posix().split("/models/")[-1], "epoch", epoch, "val", f"{val:.7g}",
                  "seconds", round(elapsed, 1), flush=True)
            accumulated, start = elapsed, perf_counter()
    model.load_state_dict(best_state)
    write_torch(folder/"best.pt", best_state)
    return accumulated, best_epoch, best


def load_dataset(domain):
    if domain == "clean":
        archive = HERE/"cache/binned_290x151.npz"
        source = json.loads((HERE/"cache/preparation_290x151.json").read_text())
        provenance = dict(dataset_revision="canonical_clean_grid290", source_grid=[290,151],
                          source_preparation="cache/preparation_290x151.json")
    else:
        archive = HERE/"cache/corrected_noisy_supervised/290x151/inputs.npz"
        source = json.loads((HERE/"corrected_noisy_results/grid290/preparation.json").read_text())
        provenance = {k:source[k] for k in ("dataset_revision","source_grid","source_folder","source_sha256","index_sha256")}
    digest = digest_file(archive)
    if domain == "gaussian_noisy" and digest != source["input_sha256"]:
        raise ValueError("Corrected-noisy input archive differs from benchmark")
    provenance.update(input_sha256=digest, input_archive=archive.relative_to(HERE).as_posix())
    with np.load(archive, allow_pickle=False) as z:
        common = {k:z[k] for k in ("ids","split","theta","iota","tau","mask","chosen")}
    field = mmap_grid_field(archive,domain)
    return field,common,provenance


def run(data, target, domain, k, arch, seed, provenance):
    name = f"{domain}__{k}__{arch}"
    result = OUT/f"seed{seed}"/name
    folder = OUT/"models"/domain/f"{k}_current"/f"seed_{seed}"/arch
    origin = HERE/"trained_models/grid_290x151"/domain/f"{k}_current"/f"seed_{seed}"/arch/"manifest.json"
    baseline = json.loads(origin.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    result.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = dict(objective=OBJECTIVE, domain=domain, currents=k, architecture=arch, seed=seed,
                       input_sha256=provenance["input_sha256"], baseline_manifest_sha256=digest_file(origin))
    index = data["splits"]["test"]
    rows = index.cpu().numpy()
    ids = data["ids"][rows]
    if result.with_suffix(".json").is_file():
        info = json.loads(result.with_suffix(".json").read_text())
        if info["fingerprint"] != fingerprint or digest_file(folder/"best.pt") != info["checkpoint_sha256"]:
            raise ValueError(f"Incompatible completed fit at {folder}")
        with np.load(result.with_suffix(".npz")) as z:
            np.testing.assert_array_equal(z["ids"], ids)
        return
    torch.manual_seed(seed)
    model = (FNO(k) if arch == "fno" else ConvMLP(k,290)).cuda()
    if n_params(model) != baseline["trainable_real_parameters"]:
        raise ValueError("Model size differs from baseline")
    rms = baseline["inputs"]
    np.testing.assert_allclose(data["scales"], [rms["concentration_deviation_rms"],rms["velocity_rms"]], rtol=1.e-5)
    print("Training", name, "seed", seed, flush=True)
    seconds, best_epoch, best = fit(model,data,target,seed,folder,fingerprint)
    model.eval()
    with torch.no_grad():
        x = data["feat"][index]
        model(x[:32])
        sync()
        start = perf_counter()
        for _ in range(10):
            predicted = torch.cat([model(b).sigmoid() for b in x.split(128)])
        sync()
        test_s = (perf_counter()-start)/10
    predictions = predicted.cpu().numpy()
    if not np.isfinite(predictions).all() or predictions.shape != (len(rows),8):
        raise ValueError("Invalid held-out predictions")
    with result.with_suffix(".partial").open("wb") as f:
        np.savez(f,ids=ids,theta=predictions,lo=data["bounds"][rows,0],hi=data["bounds"][rows,1],
                 truth=data["truth"][index].cpu().numpy())
    result.with_suffix(".partial").replace(result.with_suffix(".npz"))
    info = dict(**fingerprint, fingerprint=fingerprint, loss=OBJECTIVE, curve_points=N_POINTS,
                n_space=290,n_time=151,epochs=EPOCHS,batch_size=BATCH,parameters=n_params(model),
                train_s=seconds,test_s=test_s,test_repeats=10,test_batch=128,best_epoch=best_epoch,
                best_val_curve_loss=best,n_train=len(data["splits"]["train"]),n_val=len(data["splits"]["val"]),
                n_test=len(rows),input_rms=data["scales"],checkpoint_sha256=digest_file(folder/"best.pt"),
                optimizer="AdamW",learning_rate=.001,weight_decay=.01,scheduler="CosineAnnealingLR per batch",
                torch_version=torch.__version__,device=torch.cuda.get_device_name(),tf32=False,source=provenance)
    manifest = dict(info,model=baseline["model"],inputs=baseline["inputs"],outputs=baseline["outputs"],
                    baseline_manifest=origin.relative_to(HERE).as_posix(),entrypoint=Path(__file__).name,
                    trainer_sha256=digest_file(Path(__file__)),validation_selection="Earliest minimum validation curve loss",
                    train_history="Sample-weighted pre-update minibatch terms over the shuffled training epoch",
                    normalization="Curve bounds from selected valid observations; intersect c_nd with [0,2]",
                    evaluation_archive=result.with_suffix(".npz").relative_to(HERE).as_posix(),shuffle_seed=seed+1)
    save_json(folder/"manifest.json", manifest)
    save_json(result.with_suffix(".json"), info)
    (folder/"resume.pt").unlink(missing_ok=True)
    print("Completed", name, seed, round(seconds,1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", nargs="+", choices=["clean","gaussian_noisy"], default=["clean","gaussian_noisy"])
    parser.add_argument("--currents", nargs="+", type=int, choices=[1,3], default=[1,3])
    parser.add_argument("--arch", nargs="+", choices=["conv_mlp","fno"], default=["conv_mlp","fno"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=[0,1,2], default=[0,1,2])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for domain in args.domain:
        field, common, provenance = load_dataset(domain)
        for k in args.currents:
            print("Preparing", domain, k, flush=True)
            data = prepare_supervised(field, common, k, "cuda")
            target = targets(data)
            for seed in args.seeds:
                for arch in args.arch:
                    run(data,target,domain,k,arch,seed,provenance)
            del data, target
            torch.cuda.empty_cache()
        del field, common


if __name__ == "__main__":
    main()
