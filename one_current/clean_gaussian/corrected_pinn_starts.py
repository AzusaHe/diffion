"""Rebuild the archived 20 × 13 FNO+TTT and forward-field starts on the corrected inputs."""
import argparse
import json
import subprocess
from time import perf_counter

import numpy as np
import torch

from corrected_grid_inputs import REVISION, digest_file, pack
from learn import FNO, HERE, RATES, STEPS, adapt, prepare, save_json, score, sync


DOMAIN = "gaussian_noisy"
OUT = HERE / "corrected_binned_pinn_results" / "starts"


def save_npz(path, **values):
    pending = path.with_suffix(".tmp.npz")
    np.savez(pending, **values)
    pending.replace(path)


def run(archive, provenance, count, solver_python):
    leaf = HERE / f"trained_models/grid_20x13/{DOMAIN}/{count}_current/seed_0/fno"
    stem = f"{DOMAIN}__{count}__fno"
    fit = HERE / "corrected_noisy_results/grid20/seed0" / stem
    meta = json.loads(fit.with_suffix(".json").read_text())
    manifest = json.loads((leaf / "manifest.json").read_text())
    weights = leaf / "best.pt"
    expected = dict(dataset_revision=REVISION, source_grid=[20,13], seed=0, currents=count,
                    input_sha256=provenance["input_sha256"], source_sha256=provenance["source_sha256"])
    if any(meta.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Incompatible FNO start for {stem}")
    weight_hash = digest_file(weights)
    if weight_hash != manifest["checkpoint"]["sha256"]:
        raise ValueError(f"Checkpoint mismatch at {leaf}")
    destination = OUT / (stem + "_ttt")
    field_path = OUT / f"{DOMAIN}__{count}__seedfield.npz"
    if destination.with_suffix(".json").is_file() and field_path.is_file():
        saved = json.loads(destination.with_suffix(".json").read_text())
        if any(saved.get(key) != value for key, value in {**expected,"weight_sha256":weight_hash}.items()):
            raise ValueError(f"Inconsistent saved starts for {stem}")
        if saved["predictions_sha256"] != digest_file(destination.with_suffix(".npz")) or saved["seedfield_sha256"] != digest_file(field_path):
            raise ValueError(f"Incomplete saved starts for {stem}")
        return
    with np.load(archive) as z:
        data = prepare(z, DOMAIN, count, "cuda")
        ids = data["ids"]
        test = data["splits"]["test"][:8]
        take = test.cpu().numpy()
        picks = z["chosen"][take,:count]
    model = FNO(count).to("cuda").eval()
    model.load_state_dict(torch.load(weights, map_location="cuda", weights_only=True))
    np.testing.assert_allclose(data["scales"], meta["input_rms"], rtol=1e-5)
    with np.load(fit.with_suffix(".npz")) as original, torch.no_grad():
        np.testing.assert_array_equal(ids[take], original["ids"][:8])
        raw_test = original["theta"][:8].copy()
        np.testing.assert_allclose(model(data["feat"][test]).sigmoid().cpu(), raw_test, atol=2e-5, rtol=0)
        np.testing.assert_array_equal(data["bounds"][take], np.column_stack((original["lo"][:8], original["hi"][:8])))
    has_interval = data["fields"]["valid"].flatten(1).any(dim=1)
    val = data["splits"]["val"][:100]
    valid_val = has_interval[val]
    with torch.no_grad():
        initial_val = model(data["feat"][val]).sigmoid().cpu().numpy()
    scores = {}
    sync()
    start = perf_counter()
    for rate in RATES:
        predictions = initial_val.copy()
        predictions[valid_val.cpu().numpy()] = np.concatenate([adapt(model, data, rows, rate, STEPS) for rows in val[valid_val].split(64)])
        scores[rate] = score(predictions, data, val)
        print(stem, "validation", rate, scores[rate], flush=True)
    sync()
    tune_s = perf_counter()-start
    rate = min(scores, key=scores.get)
    valid_test = has_interval[test].cpu().numpy()
    theta = raw_test.copy()
    idx = test[has_interval[test]]
    start = perf_counter()
    theta[valid_test] = adapt(model, data, idx, rate, STEPS)
    sync()
    adapt_s = perf_counter()-start
    if not np.isfinite(theta).all():
        raise ValueError(f"Nonfinite corrected starting coefficients in {stem}")
    # The binned benchmark compares batched throughput. Charge a share of adaptation
    # only to materials that actually underwent AdamW updates.
    init_s = np.full(len(test), meta["test_s"] / meta["n_test"])
    init_s[valid_test] += adapt_s / len(idx)
    save_npz(destination.with_suffix(".npz"), ids=ids[take], current_indices=picks,
             theta=theta, theta0=raw_test, lo=data["bounds"][take,0], hi=data["bounds"][take,1],
             ttt_updates=STEPS*valid_test.astype(int), init_s=init_s)
    active = np.flatnonzero(valid_test)
    subprocess.run([solver_python, str(HERE / "corrected_pinn_seedfield.py"), str(archive),
                    str(destination.with_suffix(".npz")), str(field_path), str(count), meta["input_sha256"]], check=True)
    info = dict(**expected, domain=DOMAIN, n_train=meta["n_train"], n_val=100, n_test=len(test),
                adapted_val=int(valid_val.sum()), adapted_test=len(active), weight_sha256=weight_hash,
                source_folder=meta["source_folder"], train_s=meta["train_s"], tune_s=tune_s, test_s=float(init_s.sum()),
                per_s=float(init_s.mean()), ttt_s=adapt_s, ttt_steps=STEPS, ttt_lr=rate,
                validation_score_by_rate=scores, test_batch=len(active), base_test_s_per_material=meta["test_s"]/meta["n_test"],
                device=torch.cuda.get_device_name(), predictions_sha256=digest_file(destination.with_suffix(".npz")),
                seedfield_sha256=digest_file(field_path), objective="Finite-volume conservation residual",
                no_temporal_interval="Frozen corrected FNO prediction with zero adaptation steps.",
                timing="Per-material init_s includes seed-zero inference throughput and an equal share of batched TTT wall time when adapted.")
    save_json(destination.with_suffix(".json"),info)
    print(stem,"starts and seedfields ready",ids[take].tolist(),rate,flush=True)


if __name__ == "__main__":
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-python", default=sys.executable, help="Python environment with Numba")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    inputs, prep = pack(20)
    for currents in (1,3):
        run(inputs, prep, currents, args.solver_python)
