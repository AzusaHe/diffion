"""Native corrected observations and frozen starts used by the downsampled PINNs."""
import json
from functools import lru_cache

import numpy as np

from corrected_grid_inputs import GRIDS, OUTPUT, REVISION, digest_file
from prepare import CACHE, DATA, HERE


RESULTS = HERE / "corrected_binned_pinn_results"
STARTS = RESULTS / "starts"
DOMAIN = "gaussian_noisy"
PILOT_IDS = (2, 3, 11, 21, 22, 32, 37, 45)


@lru_cache(maxsize=4)
def load_corrected(count, space=20):
    if count not in (1, 3) or space not in (20, 40):
        raise ValueError("Expected one or three currents at 20 × 13 or 40 × 26")
    nt = GRIDS[space]
    archive = CACHE / "corrected_noisy_supervised" / f"{space}x{nt}" / "inputs.npz"
    prep = json.loads((OUTPUT / f"grid{space}" / "preparation.json").read_text())
    if (prep["dataset_revision"] != REVISION or prep["source_grid"] != [space, nt]
            or digest_file(archive) != prep["input_sha256"]):
        raise ValueError(f"Corrected grid or input fingerprint differs at {archive}")
    with np.load(archive, allow_pickle=False) as packed:
        test = np.flatnonzero(packed["split"] == "test")[:8]
        ids = packed["ids"][test]
        choices = packed["chosen"][test, :count]
        currents = packed["iota"][test, :count]
        times = packed["tau"][test, :count]
        mask = packed["mask"][test, :count]
        field = packed[DOMAIN][test, :count]
    np.testing.assert_array_equal(ids, PILOT_IDS)
    np.testing.assert_array_equal(np.isfinite(field), np.broadcast_to(mask[..., None], field.shape))
    for i, mid in enumerate(ids):
        raw, = (DATA / prep["source_folder"]).glob(f"*/samples/material_{mid:06d}.npz")
        with np.load(raw, allow_pickle=False) as source:
            pick = choices[i]
            np.testing.assert_array_equal(source["material_sample_id"], mid)
            np.testing.assert_array_equal(source["iota"][pick], currents[i])
            np.testing.assert_array_equal(source["concentration_nd"][pick], field[i])
            np.testing.assert_array_equal(source["valid_time_mask"][pick], mask[i])
            source_times = source["tau"]
            source_times = np.broadcast_to(source_times, mask[i].shape) if source_times.ndim == 1 else source_times[pick]
            np.testing.assert_array_equal(source_times[mask[i]], times[i][mask[i]])
    frames = mask.sum(axis=-1)
    eligible = frames.max(axis=1) >= 2
    ineligible = [dict(id=int(ids[i]), current_indices=choices[i].tolist(),
                       valid_frames=frames[i].tolist(), reason="Only the initial frame is observed for every selected current.")
                  for i in np.flatnonzero(~eligible)]
    info = dict(dataset_revision=REVISION, source_grid=[space, nt], source_folder=prep["source_folder"],
                input_sha256=prep["input_sha256"], source_sha256=prep["source_sha256"],
                candidate_material_ids=ids.tolist(), ineligible=ineligible,
                observed_frames=frames[eligible].tolist(), source_domain=DOMAIN,
                singleton_policy="Retain measured concentration and spatial concentration slopes. Velocity and positive-time collocation require an observed interval.")
    if space == 40:
        info["historical_source_grid"] = [40, 104]
    return ids[eligible], choices[eligible], currents[eligible], times[eligible], field[eligible], info


def start_metadata(count):
    stem = STARTS / f"{DOMAIN}__{count}__fno_ttt"
    metadata = json.loads(stem.with_suffix(".json").read_text())
    prep = load_corrected(count)[-1]
    expected = dict(domain=DOMAIN, currents=count, seed=0, ttt_steps=150,
                    input_sha256=prep["input_sha256"], source_sha256=prep["source_sha256"],
                    dataset_revision=REVISION, source_grid=[20,13])
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Incompatible initializer in {stem}")
    return metadata


def start_record(ids, count):
    metadata = start_metadata(count)
    archive = STARTS / f"{DOMAIN}__{count}__fno_ttt.npz"
    archive_sha = digest_file(archive)
    if archive_sha != metadata["predictions_sha256"]:
        raise ValueError(f"FNO+TTT predictions differ from recorded fingerprint: {archive}")
    with np.load(archive, allow_pickle=False) as source:
        np.testing.assert_array_equal(source["ids"], PILOT_IDS)
        index = {int(mid): i for i, mid in enumerate(source["ids"])}
        rows = [index[int(mid)] for mid in ids]
        theta = source["theta"][rows]
        ttt = source["ttt_updates"][rows]
    if not np.isfinite(theta).all() or np.any((theta < 0) | (theta > 1)) or not np.isin(ttt, [0, 150]).all():
        raise ValueError(f"Invalid estimates or update counts in {archive}")
    np.testing.assert_array_equal(ttt, [150 if int(mid) in load_corrected(count)[0] else 0 for mid in ids])
    return np.clip(theta, 1.e-5, 1.-1.e-5), ttt, archive_sha


def start_theta(ids, count):
    return start_record(ids, count)[0]


def seed_field(ids, count):
    source = STARTS / f"{DOMAIN}__{count}__seedfield.npz"
    meta = start_metadata(count)
    if digest_file(source) != meta["seedfield_sha256"]:
        raise ValueError(f"Solver field differs from recorded fingerprint: {source}")
    with np.load(source, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["ids"], ids)
        if str(archive["initializer_sha256"]) != meta["predictions_sha256"] or str(archive["input_sha256"]) != meta["input_sha256"]:
            raise ValueError(f"Solver field belongs to another initializer or observation grid: {source}")
        return archive["field"], float(archive["elapsed_s"])
