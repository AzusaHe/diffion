"""Infer corrected-noise FNO starts on the validation pilot and replay held-out controls."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[4]
BENCH = OUT.parents[2] / "clean_gaussian"
INDEX = BENCH / "corrected_noisy_results/material_index.npz"
NOISY = PROJECT / "latest_synthetic_ml/data/Corrected_noisy_data/290_151_noised"
sys.path.insert(0, str(BENCH))
from trained_models.inference import load_checkpoint


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with np.load(INDEX) as source:
        ids, selections, iotas, split = [source[name] for name in ("ids", "chosen", "iota", "split")]
    val = np.flatnonzero(split == "val")[:8]
    controls = np.flatnonzero(split == "test")[:8]
    rows = np.r_[val, controls]
    pilot = json.loads((OUT.parent / "protocol.json").read_text(encoding="utf-8"))
    assert sha(INDEX) == pilot["splits_sha256"]
    np.testing.assert_array_equal(ids[val], pilot["ids"])
    np.testing.assert_array_equal(selections[val], pilot["current_indices"])
    assert set(ids[val]).isdisjoint(ids[split == "train"]) and set(ids[val]).isdisjoint(ids[split == "test"])
    concentration, times, mask = [], [], []
    sources = {}
    for ix in rows:
        mid = int(ids[ix])
        src, = NOISY.glob(f"*/samples/material_{mid:06d}.npz")
        with np.load(src) as z:
            assert int(z["material_sample_id"]) == mid
            np.testing.assert_array_equal(z["noise_seed"], [20261124, 290, mid])
            np.testing.assert_array_equal(z["iota"][selections[ix]], iotas[ix])
            c = z["concentration_nd"][selections[ix]]
            m = z["valid_time_mask"][selections[ix]]
            assert c.shape == (3, 151, 290)
            np.testing.assert_array_equal(np.isfinite(c).all(-1), m)
            concentration.append(c)
            mask.append(m)
            times.append(np.tile(z["tau"], (3, 1)))
        sources[mid] = {"path": src.relative_to(PROJECT).as_posix(), "sha256": sha(src)}
    c, t, m = [np.stack(values) for values in (concentration, times, mask)]
    starts = {"ids": ids[val], "current_indices": selections[val]}
    provenance = {"cohort": "First 8 validation materials in the original material index. The FNO training split is disjoint. Validation was used to select the saved FNO checkpoints.",
                  "validation_ids": ids[val].tolist(), "held_out_control_ids": ids[controls].tolist(),
                  "device": device, "torch_version": str(torch.__version__),
                  "source_files": sources, "index_sha256": sha(INDEX), "models": {}}
    for k in (1, 3):
        leaf = BENCH / f"trained_models/grid_290x151/gaussian_noisy/{k}_current/seed_0/fno"
        manifest = json.loads((leaf / "manifest.json").read_text(encoding="utf-8"))
        assert (manifest["domain"], manifest["architecture"], manifest["currents"], manifest["seed"],
                manifest["inputs"]["rms_fit_split"]) == ("gaussian_noisy", "fno", k, 0, "train")
        model = load_checkpoint(leaf).to(device).eval()
        pred = model(c[:, :k], t[:, :k], iotas[rows, :k], m[:, :k]).cpu().numpy()
        assert pred.shape == (16, 8) and np.isfinite(pred).all() and np.all((pred>0) & (pred<1))
        path = BENCH / manifest["files"]["predictions_from_benchmark_root"]
        assert sha(path) == manifest["files"]["predictions_sha256"]
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"][:8], ids[controls])
            expected = z["theta"][:8]
        diff = float(np.max(np.abs(pred[8:] - expected)))
        np.testing.assert_allclose(pred[8:], expected, atol=5e-5, rtol=0.)
        starts[f"theta{k}"] = np.clip(pred[:8].astype(np.float64), 1.e-5, 1.-1.e-5)
        provenance["models"][k] = dict(checkpoint=leaf.relative_to(PROJECT).as_posix(), checkpoint_sha256=sha(leaf/"best.pt"),
                                        manifest_sha256=sha(leaf/"manifest.json"), train_rms=model.input_rms.cpu().tolist(),
                                        recorded_controls=path.relative_to(PROJECT).as_posix(), controls_sha256=sha(path),
                                        maximum_control_abs_difference=diff)
        print(f"{k} currents: max control difference {diff:.8g}")
    dst = OUT / "starts.npz"
    tmp = OUT / "starts.building.npz"
    np.savez(tmp, **starts)
    tmp.replace(dst)
    provenance["initialization_file_sha256"] = sha(dst)
    (OUT / "starts_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
