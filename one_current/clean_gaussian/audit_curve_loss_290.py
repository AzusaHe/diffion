"""Independently replay and score held-out curve-loss and coefficient-loss fits on CPU."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from grid40_prepare import mmap_grid_field
from trained_models.inference import features_from_observations, load_checkpoint


HERE = Path(__file__).resolve().parent
OUT = HERE / "curve_loss_290_results"
MODELS = HERE / "trained_models" / "grid_290x151"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def curve_errors(theta, truth, low, high):
    # de Casteljau interpolation is independent of the training/evaluation Bernstein implementation.
    low, high = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
    u = np.linspace(np.maximum(low, 0), np.minimum(high, 2), 301, axis=1) / 2
    if not np.all(u[:, -1] > u[:, 0]):
        raise ValueError("Empty observed concentration interval")
    def curves(controls):
        values = controls.astype(np.float64).reshape(-1, 1, 2, 4)
        fraction = u[:, :, None, None]
        for _ in range(3):
            values = (1 - fraction) * values[..., :-1] + fraction * values[..., 1:]
        return 20 ** values[:, :, 0, 0], -0.25 + 1.25 * values[:, :, 1, 0]
    d, t = curves(theta)
    true_d, true_t = curves(truth)
    relative_d = np.linalg.norm(d - true_d, axis=1) / np.linalg.norm(true_d, axis=1)
    absolute_t = np.sqrt(np.mean(np.square(t - true_t), axis=1))
    return relative_d, absolute_t


def observe(field, common, rows, currents):
    low, high = [], []
    for first in range(0, len(rows), 16):
        batch = rows[first:first + 16]
        raw = field[batch, :currents]
        valid = common["mask"][batch, :currents]
        np.testing.assert_array_equal(np.isfinite(raw).all(-1), valid)
        np.testing.assert_array_equal(np.isfinite(raw).any(-1), valid)
        low.extend(np.nanmin(raw, axis=(1, 2, 3)))
        high.extend(np.nanmax(raw, axis=(1, 2, 3)))
    return np.array(low), np.array(high)


def features(field, common, rows, currents, scales):
    def f32(array):
        return torch.as_tensor(array, dtype=torch.float32)
    return features_from_observations(
        f32(field[rows, :currents]), f32(common["tau"][rows, :currents]),
        f32(common["iota"][rows, :currents]), torch.as_tensor(common["mask"][rows, :currents]),
        f32(scales))


def check_baseline(leaf, mid, currents, reference, truth, bounds, feature, sample):
    meta = json.loads((leaf / "manifest.json").read_text())
    tr = meta["training"]
    assert (tr["n_train"], tr["n_validation"], tr["n_test"]) == (1402, 156, 389)
    assert (tr["epochs"], tr["batch_size"], tr["scheduler_steps"]) == (100, 64, 2200)
    assert (tr["optimizer"], tr["initial_learning_rate"], tr["weight_decay"]) == ("AdamW", .001, .01)
    assert tr["shuffle_seed"] == meta["seed"] + 1
    assert meta["selected_current_slots_one_based"] == list(range(1, currents + 1))
    model = load_checkpoint(leaf).network
    file = HERE / meta["files"]["predictions_from_benchmark_root"]
    with np.load(file) as z:
        np.testing.assert_array_equal(z["ids"], mid)
        np.testing.assert_array_equal(z["lo"], bounds[0])
        np.testing.assert_array_equal(z["hi"], bounds[1])
        theta = z["theta"]
    replay = model(feature).sigmoid().numpy()
    np.testing.assert_allclose(replay, theta[sample], rtol=0, atol=5e-5)
    d, t = curve_errors(theta, truth, *bounds)
    np.testing.assert_allclose(np.median(d[:300]) * 100, float(reference["D_median_pct"]), rtol=0, atol=.001)
    np.testing.assert_allclose(np.median(t[:300]), float(reference["t_median_rmse"]), rtol=0, atol=1e-5)
    return {"training_s": meta["timing"]["training_seconds"], "checkpoint_sha256": sha256(leaf / "best.pt"),
            "D_relative_L2_pct_300": float(np.median(d[:300]) * 100), "t_RMSE_300": float(np.median(t[:300])),
            "max_sample_replay_error": float(np.abs(replay - theta[sample]).max())}


def check_new(leaf, stem, baseline_leaf, mid, truth, bounds, feature, sample, data_digest, validation):
    meta = json.loads((leaf / "manifest.json").read_text())
    complete = json.loads(stem.with_suffix(".json").read_text())
    base = json.loads((baseline_leaf / "manifest.json").read_text())
    assert meta["model"] == base["model"] and meta["outputs"] == base["outputs"]
    assert (meta["n_train"], meta["n_val"], meta["n_test"]) == (1402, 156, 389)
    assert (meta["n_space"], meta["n_time"], meta["epochs"], meta["batch_size"]) == (290, 151, 100, 64)
    assert (meta["curve_points"], meta["optimizer"], meta["learning_rate"], meta["weight_decay"]) == (301, "AdamW", .001, .01)
    assert meta["scheduler"] == "CosineAnnealingLR per batch" and meta["tf32"] is False
    assert meta["parameters"] == base["trainable_real_parameters"] and meta["shuffle_seed"] == base["seed"] + 1
    assert meta["baseline_manifest_sha256"] == sha256(baseline_leaf / "manifest.json")
    assert meta["input_sha256"] == data_digest and meta["checkpoint_sha256"] == sha256(leaf / "best.pt")
    assert meta["objective"] == "observed_curve_D_relative_L2_squared_plus_t_MSE_v1"
    assert all(meta[key] == value for key, value in complete.items())
    history = records(leaf / "epochs.csv")
    assert [int(r["epoch"]) for r in history] == list(range(1, 101))
    for split in ("train", "val"):
        loss, d_term, t_term = np.transpose([[float(r["".join((split, suffix))]) for suffix in
            ("_loss", "_D_relative_L2_squared", "_t_MSE")] for r in history])
        assert np.all(np.isfinite(loss)) and np.all(d_term >= 0) and np.all(t_term >= 0)
        np.testing.assert_allclose(loss, d_term + t_term, rtol=1e-6)
    assert meta["best_epoch"] == int(loss.argmin()) + 1
    np.testing.assert_allclose(meta["best_val_curve_loss"], loss.min(), rtol=0, atol=0)
    with np.load(stem.with_suffix(".npz")) as z:
        np.testing.assert_array_equal(z["ids"], mid)
        assert z["truth"].dtype == np.float32
        np.testing.assert_array_equal(z["truth"], truth.astype(np.float32))
        np.testing.assert_array_equal(z["lo"], bounds[0])
        np.testing.assert_array_equal(z["hi"], bounds[1])
        theta = z["theta"]
        assert theta.shape == (389, 8) and np.all((theta >= 0) & (theta <= 1))
    model = load_checkpoint(baseline_leaf).network
    model.load_state_dict(torch.load(leaf / "best.pt", map_location="cpu", weights_only=True), strict=True)
    replay = model(feature).sigmoid().numpy()
    np.testing.assert_allclose(replay, theta[sample], rtol=0, atol=5e-5)
    d, t = curve_errors(theta, truth, *bounds)
    result = {"checkpoint_sha256": sha256(leaf / "best.pt"), "predictions_sha256": sha256(stem.with_suffix(".npz")),
            "D_relative_L2_pct_300": float(np.median(d[:300]) * 100), "t_RMSE_300": float(np.median(t[:300])),
            "test_curve_loss_389": float(np.mean(d**2 + t**2)),
            "max_sample_replay_error": float(np.abs(replay - theta[sample]).max())}
    if validation is not None:
        batches, val_truth, val_bounds = validation
        val_theta = np.concatenate([model(x).sigmoid().numpy() for x in batches])
        val_d, val_t = curve_errors(val_theta, val_truth, *val_bounds)
        val_terms = np.array([np.mean(val_d**2), np.mean(val_t**2)])
        row = history[meta["best_epoch"] - 1]
        np.testing.assert_allclose(val_terms, [float(row["val_D_relative_L2_squared"]), float(row["val_t_MSE"])],
                                   rtol=3e-4, atol=1e-7)
        result.update(replayed_validation_loss_156=float(val_terms.sum()), validation_logged_loss=float(loss.min()))
    return result


def verify_report():
    replay = json.loads((OUT / "independent_audit.json").read_text())
    runs = records(OUT / "by_seed.csv")
    condition_scores = defaultdict(list)
    assert len(replay["curve_models"]) == len(replay["baselines"]) == 24
    assert len(runs) == 48
    for row in runs:
        key = row["domain"], row["currents"], row["architecture"]
        tag = f"seed{row['seed']}/{'__'.join(key)}"
        independent = replay["curve_models" if row["objective"] == "curve" else "baselines"][tag]
        values = independent["D_relative_L2_pct_300"], independent["t_RMSE_300"]
        np.testing.assert_allclose([float(row["D_rel_L2_pct"]), float(row["t_RMSE"])], values, rtol=1e-10)
        condition_scores[key + (row["objective"],)].append(values)
    summaries = records(OUT / "summary.csv")
    assert len(summaries) == len(condition_scores) == 16
    for row in summaries:
        key = tuple(row[name] for name in ("domain", "currents", "architecture", "objective"))
        values = np.array(condition_scores[key])
        assert values.shape == (3, 2) and int(row["n_test"]) == 300
        for stat, expected in (("mean", values.mean(0)), ("sd", values.std(0, ddof=1))):
            np.testing.assert_allclose([float(row["D_rel_L2_pct_"+stat]), float(row["t_RMSE_"+stat])],
                                       expected, rtol=1e-9)
    print("Verified all 48 run medians and 16 aggregate mean/SD pairs in the 300-material comparison.")


@torch.inference_mode()
def replay_test(allow_partial):
    """Check every exported coefficient for the entire 389-material test split."""
    torch.set_num_threads(2)
    protocol = json.loads((HERE / "cross_domain_290_results/protocol.json").read_text())
    report = OUT / "heldout_replay.json"
    results = json.loads(report.read_text()) if report.is_file() else {}
    for domain, source in protocol["domains"].items():
        archive = HERE / source["archive"]
        assert sha256(archive) == source["archive_sha256"]
        with np.load(archive) as z:
            rows = np.flatnonzero(z["split"] == "test")
            ids = z["ids"][rows]
            common = {key: z[key] for key in ("mask", "tau", "iota")}
        field = mmap_grid_field(archive, domain)
        for currents in (1, 3):
            batches = None
            for seed in (0, 1, 2):
                for arch in ("fno", "conv_mlp"):
                    name = f"seed{seed}/{domain}__{currents}__{arch}"
                    subpath = Path(domain) / f"{currents}_current/seed_{seed}" / arch
                    base = MODELS / subpath
                    orig = json.loads((base / "manifest.json").read_text())
                    versions = [("coefficient", base / "best.pt", HERE / orig["files"]["predictions_from_benchmark_root"])]
                    if (OUT / name).with_suffix(".json").is_file():
                        versions.append(("curve", OUT / "models" / subpath / "best.pt", (OUT / name).with_suffix(".npz")))
                    elif not allow_partial:
                        raise FileNotFoundError((OUT / name).with_suffix(".json"))
                    for objective, weights, path in versions:
                        key = f"{objective}/{name}"
                        identity = {"input_sha256":source["archive_sha256"], "weights_sha256":sha256(weights),
                                    "prediction_sha256":sha256(path), "n_test":len(ids)}
                        if key in results and all(results[key].get(k) == v for k,v in identity.items()):
                            continue
                        model = load_checkpoint(base)
                        if objective == "curve":
                            model.network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
                        if batches is None:
                            batches = [features(field, common, rows[i:i+8], currents, model.input_rms)
                                       for i in range(0, len(rows), 8)]
                        prediction = np.concatenate([model.network(x).sigmoid().numpy() for x in batches])
                        with np.load(path) as z:
                            np.testing.assert_array_equal(z["ids"], ids)
                            expected = z["theta"]
                        assert prediction.shape == expected.shape == (389, 8)
                        np.testing.assert_allclose(prediction, expected, rtol=0, atol=5e-5)
                        results[key] = dict(identity, max_abs_coefficient_difference=float(np.abs(prediction-expected).max()))
                        temp = report.with_suffix(".tmp")
                        temp.write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
                        temp.replace(report)
    if not allow_partial:
        assert len(results) == 48
    print(f"Independent full test-set CPU replay agrees for {len(results)} checkpoints ({len(results)*389} material fits).")


@torch.inference_mode()
def audit(allow_partial, replay_validation):
    torch.set_num_threads(2)
    protocol = json.loads((HERE / "cross_domain_290_results/protocol.json").read_text())
    index_path = HERE / "corrected_noisy_results/material_index.npz"
    assert sha256(index_path) == protocol["material_index_sha256"]
    with np.load(index_path) as z:
        index = dict(z)
    rows = np.flatnonzero(index["split"] == "test")
    val_rows = np.flatnonzero(index["split"] == "val")
    mid = index["ids"][rows]
    truth = index["theta"][rows]
    assert (len(rows), len(set(mid))) == (389, 389)
    matched = {int(r["material_id"]) for r in records(HERE / "cross_domain_290_results/materials.csv") if r["first300"] == "1"}
    assert set(mid[:300]) == matched and len(matched) == 300
    references = {(r["train_domain"], int(r["currents"]), int(r["seed"]), r["architecture"]): r
                  for r in records(HERE / "cross_domain_290_results/summary.csv")
                  if r["train_domain"] == r["test_domain"] and r["n_test"] == "300"}
    sample = np.array([0, 153, 299, 388])
    summary = {"test_materials": len(rows), "matched_materials": len(matched), "field_hashes": {},
               "cpu_replay_test_ids": mid[sample].tolist(), "baselines": {}, "curve_models": {}}
    for domain, source in protocol["domains"].items():
        archive = HERE / source["archive"]
        digest = sha256(archive)
        assert digest == source["archive_sha256"]
        summary["field_hashes"][domain] = digest
        with np.load(archive) as z:
            for key, value in index.items():
                np.testing.assert_array_equal(z[key], value)
            common = {key: z[key] for key in ("mask", "tau", "iota")}
        field = mmap_grid_field(archive, domain)
        assert field.shape == (1947, 3, 151, 290)
        for currents in (1, 3):
            bounds = observe(field, common, rows, currents)
            first = load_checkpoint(MODELS / domain / f"{currents}_current/seed_0/fno")
            scales = first.input_rms
            feature = features(field, common, rows[sample], currents, scales)
            validation = None
            if replay_validation and any(OUT.glob(f"seed*/{domain}__{currents}__*.json")):
                batches = [features(field, common, val_rows[i:i+8], currents, scales)
                           for i in range(0, len(val_rows), 8)]
                validation = (batches, index["theta"][val_rows], observe(field, common, val_rows, currents))
            for seed in (0, 1, 2):
                for architecture in ("fno", "conv_mlp"):
                    subpath = Path(domain) / f"{currents}_current/seed_{seed}" / architecture
                    baseline_leaf = MODELS / subpath
                    name = f"{domain}__{currents}__{architecture}"
                    tag = f"seed{seed}/{name}"
                    reference = references[domain, currents, seed, architecture]
                    meta = json.loads((baseline_leaf / "manifest.json").read_text())
                    np.testing.assert_allclose([meta["inputs"]["concentration_deviation_rms"],
                                                meta["inputs"]["velocity_rms"]], scales.numpy(), atol=0, rtol=0)
                    summary["baselines"][tag] = check_baseline(
                        baseline_leaf, mid, currents, reference, truth, bounds, feature, sample)
                    stem = OUT / tag
                    if not stem.with_suffix(".json").is_file():
                        if allow_partial:
                            continue
                        raise FileNotFoundError(stem.with_suffix(".json"))
                    leaf = OUT / "models" / subpath
                    summary["curve_models"][tag] = check_new(leaf, stem, baseline_leaf, mid, truth, bounds, feature,
                                                             sample, digest, validation)
    assert len(summary["baselines"]) == 24
    out_path = OUT / "independent_audit.json"
    out_path.parent.mkdir(exist_ok=True, parents=True)
    temp = out_path.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temp.replace(out_path)
    print(f'Passed independent CPU replay for {len(summary["baselines"])} reference and {len(summary["curve_models"])} curve-loss models.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--replay-validation", action="store_true",
                        help="Re-evaluate every validation material at each completed best checkpoint.")
    parser.add_argument("--check-report", action="store_true",
                        help="Verify all final report D and t statistics against a completed independent audit.")
    parser.add_argument("--replay-test", action="store_true",
                        help="Regenerate all exported held-out coefficients on CPU and verify their values.")
    args = parser.parse_args()
    if args.check_report:
        verify_report()
    elif args.replay_test:
        replay_test(args.allow_partial)
    else:
        audit(args.allow_partial, args.replay_validation)
