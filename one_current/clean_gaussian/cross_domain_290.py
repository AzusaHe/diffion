"""Evaluate frozen clean/noisy 290-grid checkpoints on both held-out observation domains."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch

from corrected_grid_inputs import OUTPUT as CORRECTED, digest_file
from derivative_input_290 import get_source
from grid40_prepare import mmap_grid_field
from report import HERE, errors
from trained_models.inference import features_from_observations, load_checkpoint
from ttt_290_score import write_csv


OUT = HERE / "cross_domain_290_results"
DOMAINS = ("clean", "gaussian_noisy")
ARCHITECTURES = ("fno", "conv_mlp")
REPEATS, BATCH = 10, 128


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def model_directory(domain, currents, seed, architecture):
    return HERE/"trained_models"/"grid_290x151"/domain/f"{currents}_current"/f"seed_{seed}"/architecture


@torch.inference_mode()
def target_features(field, common, rows, k, scales, device):
    sync(device)
    start = perf_counter()
    data = torch.empty((len(rows), 5*k+1, 151, 290), dtype=torch.float32, device=device)
    bounds = np.empty((len(rows), 2), dtype=np.float32)
    for offset in range(0, len(rows), 24):
        selected = rows[offset:offset+24]
        raw = field[selected, :k]
        valid = common["mask"][selected, :k]
        np.testing.assert_array_equal(np.isfinite(raw).all(-1), valid)
        bounds[offset:offset+len(selected), 0] = np.nanmin(raw, axis=(1,2,3))
        bounds[offset:offset+len(selected), 1] = np.nanmax(raw, axis=(1,2,3))
        def tensor(value, dtype):
            return torch.as_tensor(value, dtype=dtype, device=device)
        data[offset:offset+len(selected)] = features_from_observations(
            tensor(raw, torch.float32), tensor(common["tau"][selected,:k], torch.float32),
            tensor(common["iota"][selected,:k], torch.float32), tensor(valid, torch.bool), scales)
    if not torch.isfinite(data).all():
        raise ValueError("Nonfinite held-out features.")
    sync(device)
    return data, bounds, perf_counter()-start


@torch.inference_mode()
def predict(net, features):
    net(features[:32])
    sync(features.device)
    start = perf_counter()
    for _ in range(REPEATS):
        pred = torch.cat([net(part).sigmoid() for part in features.split(BATCH)])
    sync(features.device)
    elapsed = (perf_counter()-start)/REPEATS
    return pred.cpu().numpy(), elapsed


def evaluate(device):
    OUT.mkdir(exist_ok=True)
    summary, materials = [], []
    with np.load(CORRECTED/"material_index.npz") as z:
        index = {key:z[key] for key in z}
    test = np.flatnonzero(index["split"] == "test")
    ids, truth = index["ids"][test], index["theta"][test]
    if len(ids) != 389 or len(set(ids)) != len(ids):
        raise ValueError("Expected all 389 distinct held-out materials.")
    device = torch.device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    sources = {}
    for target in DOMAINS:
        archive, revision = get_source(target)
        with np.load(archive) as z:
            for key, values in index.items():
                np.testing.assert_array_equal(z[key], values)
            common = {key:z[key] for key in ("mask", "tau", "iota")}
        field = mmap_grid_field(archive, target)
        if field.shape != (len(index["ids"]),3,151,290):
            raise ValueError(f"Unexpected input shape {field.shape}.")
        checksum = (json.loads((CORRECTED/"grid290/preparation.json").read_text())["input_sha256"]
                    if target == "gaussian_noisy" else digest_file(archive))
        sources[target] = dict(archive=archive.relative_to(HERE).as_posix(), field=target,
                               archive_sha256=checksum, dataset_revision=revision)
        for k in (1,3):
            for trained in DOMAINS:
                first = load_checkpoint(model_directory(trained,k,0,"fno"))
                scales = first.input_rms.to(device)
                data, bounds, prep_s = target_features(field, common, test, k, scales, device)
                lo, hi = bounds.T
                for seed in (0,1,2):
                    for arch in ARCHITECTURES:
                        leaf = model_directory(trained, k, seed, arch)
                        meta = json.loads((leaf/"manifest.json").read_text(encoding="utf-8"))
                        if (meta["domain"], meta["currents"], meta["seed"], meta["architecture"]) != (trained,k,seed,arch):
                            raise ValueError(f"Checkpoint metadata mismatch in {leaf}.")
                        if meta["inputs"]["rms_fit_split"] != "train":
                            raise ValueError(f"Unexpected normalization in {leaf}.")
                        model = load_checkpoint(leaf).to(device)
                        torch.testing.assert_close(model.input_rms, scales, rtol=0, atol=0)
                        theta, seconds = predict(model.network, data)
                        if not np.isfinite(theta).all() or np.any((theta<0)|(theta>1)):
                            raise ValueError(f"Invalid predictions from {leaf}.")
                        max_delta = ""
                        if trained == target:
                            original = HERE/meta["files"]["predictions_from_benchmark_root"]
                            expected_hash = meta["files"].get("predictions_sha256")
                            if expected_hash and digest_file(original) != expected_hash:
                                raise ValueError(f"Published control changed: {original}")
                            with np.load(original) as ref:
                                np.testing.assert_array_equal(ref["ids"], ids)
                                np.testing.assert_array_equal(ref["lo"], lo)
                                np.testing.assert_array_equal(ref["hi"], hi)
                                np.testing.assert_allclose(theta, ref["theta"], atol=5e-5, rtol=0)
                                max_delta = float(np.max(np.abs(theta-ref["theta"])))
                        d, t = errors(theta, truth, lo, hi)
                        keys = dict(train_domain=trained, test_domain=target, currents=k, architecture=arch, seed=seed)
                        for n in (300,389):
                            summary.append(dict(**keys, n_test=n, D_median_pct=float(np.median(d[:n])),
                                t_median_rmse=float(np.median(t[:n])), train_s=meta["timing"]["training_seconds"],
                                inference_s_full389=seconds, inference_s_per_material=seconds/len(ids),
                                normalized_feature_prep_s_full389=prep_s, max_abs_theta_diff_vs_archive=max_delta,
                                checkpoint_sha256=meta["checkpoint"]["sha256"], test_dataset_revision=revision))
                        for i, mid in enumerate(ids):
                            materials.append(dict(**keys, material_id=int(mid), current_indices=" ".join(map(str,index["chosen"][test[i],:k])),
                                first300=int(i<300), observed_c_min=lo[i], observed_c_max=hi[i], D_error_pct=d[i],
                                t_rmse=t[i], **{f"theta_{j}":float(v) for j,v in enumerate(theta[i])}))
                        print(trained, "->", target, k, arch, seed, round(float(np.median(d)),3),
                              round(float(np.median(t)),5), flush=True)
                del data
    if len(summary)!=96 or len(materials)!=48*len(ids):
        raise RuntimeError("Incomplete cross-domain comparison.")
    write_csv(OUT/"materials.csv", materials)
    write_csv(OUT/"summary.csv", summary)
    protocol = dict(grid=[290,151], domains=sources, material_index_sha256=digest_file(CORRECTED/"material_index.npz"),
        full_test=389, matched_pinn_test=300, source_training_materials=1402, source_validation_materials=156,
        currents="Index slot 0 or slots 0, 1, 2; identical in both domains.", seeds=[0,1,2],
        evaluation="Frozen validation-selected weights, no target adaptation. Apply the source-training RMS to features from the target field, its validity mask and its dimensionless observation times.",
        score="Median of material-specific D relative L2 (%) and t+ RMSE at 301 points on the target-domain observed interval intersected with [0,2].",
        controls="Held-out IDs and observed bounds exactly match the source archives; all in-domain coefficient predictions checked at absolute tolerance 5e-5.",
        timing="Mean of ten synchronized passes on the 389 held-out feature tensors, batches of 128 after a 32-material warmup; feature preparation and original training recorded separately.",
        torch_version=str(torch.__version__), device=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
        test_batch=BATCH, repeats=REPEATS, tf32=False,
        summary_sha256=digest_file(OUT/"summary.csv"), materials_sha256=digest_file(OUT/"materials.csv"))
    path = OUT/"protocol.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(protocol, indent=2)+"\n", encoding="utf-8")
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda","cpu"))
    evaluate(parser.parse_args().device)
