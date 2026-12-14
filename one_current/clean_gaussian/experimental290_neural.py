"""Evaluate stored corrected-noise inverse checkpoints and fit an experimental c/v PINN."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

from .fine_cv_pinn import DOUBLE_WIDTHS
from .fine_df_data import write_json
from .pinn_benchmark import DTYPE, engine, statistics
from .trained_models.inference import features_from_observations, load_checkpoint


HERE = Path(__file__).resolve().parent
INPUT = HERE / "experimental290_inputs"
OUT = HERE / "experimental290_results"
MODEL_BANK = HERE / "trained_models" / "grid_290x151" / "gaussian_noisy"
CASES = ("cell_b_cp3", "cell_b_cp6", "cell_a_cp3", "cell_a_cp9", "cell_g_cp3")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_case(case_id):
    path = INPUT / f"{case_id}.npz"
    with np.load(path, allow_pickle=False) as archive:
        case = {k: archive[k] for k in ("case_id", "concentration", "tau", "mask", "iota", "current_indices", "c_initial", "x_nd")}
    c, tau, mask, iota = (case[k] for k in ("concentration", "tau", "mask", "iota"))
    if (str(case["case_id"].item()) != case_id or c.shape != (1, 151, 290)
            or tau.shape != c.shape[:-1] or mask.shape != tau.shape or iota.shape != (1,)):
        raise ValueError(f"Incompatible experimental observations for {case_id}")
    np.testing.assert_array_equal(mask, np.isfinite(c).all(axis=-1))
    np.testing.assert_array_equal(mask[0], np.arange(151) < np.count_nonzero(mask))
    if np.count_nonzero(mask) < 2 or not np.all(np.diff(tau[mask]) > 0) or tau[mask][0] != 0:
        raise ValueError(f"Ordered frames including the measured initial profile required for {case_id}")
    np.testing.assert_allclose(case["x_nd"], (np.arange(290) + 0.5) / 290, atol=1e-7)
    np.testing.assert_allclose(case["c_initial"].reshape(290), c[0, 0], atol=1e-6)
    case["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return case


@torch.inference_mode()
def infer_case(case, network, device, repeats):
    synchronize(device)
    started = perf_counter()
    c, tau, iota, mask = (torch.as_tensor(case[k], dtype=dtype, device=device).unsqueeze(0)
                          for k, dtype in (("concentration", DTYPE), ("tau", DTYPE),
                                           ("iota", DTYPE), ("mask", torch.bool)))
    features = features_from_observations(c, tau, iota, mask, network.input_rms)
    synchronize(device)
    prep = perf_counter() - started
    if not torch.isfinite(features).all():
        raise ValueError("Nonfinite experimental inverse-model features")
    network.network(features).sigmoid()
    synchronize(device)
    elapsed = []
    for _ in range(repeats):
        started = perf_counter()
        theta = network.network(features).sigmoid()
        synchronize(device)
        elapsed.append(perf_counter() - started)
    theta = theta[0].cpu().numpy()
    if theta.shape != (8,) or not np.isfinite(theta).all() or np.min(theta) < 0 or np.max(theta) > 1:
        raise ValueError("Invalid experimental inverse-model prediction")
    return theta, prep, float(np.mean(elapsed))


def fit_pinn(case, theta0, device):
    """One 500-update c/v fit; use the observed first profile as a fixed differentiable IC."""
    synchronize(device)
    started = perf_counter()
    mask = case["mask"][0]
    y, tau, iota = case["concentration"][:, mask], case["tau"][:, mask], case["iota"]
    stats = statistics(y, iota, tau)
    if not np.all(np.isfinite(stats["v_obs"])) or not np.all(stats["vmask"]):
        raise ValueError("Nonfinite experimental reconstructed velocity")
    grid = engine.ObsGrid(np.arange(y.shape[1]), 290, 2)
    initial = case["c_initial"].reshape(-1)
    spline = PchipInterpolator(np.arange(290), initial)
    fixed = torch.as_tensor(spline.c, dtype=DTYPE)
    generator = torch.Generator().manual_seed(0)
    layers = [3, *DOUBLE_WIDTHS, 1]
    params = {k: engine.init_mlp(generator, layers, DTYPE) for k in ("c", "v")}
    params["initial_c_pchip"] = fixed
    x = torch.as_tensor(case["x_nd"], dtype=DTYPE)
    at_centers = torch.vmap(lambda pos: engine.initial_concentration(params, pos))(x).numpy()
    np.testing.assert_allclose(at_centers, initial, rtol=2e-6, atol=2e-6)
    options = dict(steps=500, lr=1e-3, phi_lr_mult=.1, width=DOUBLE_WIDTHS, depth=3,
                   w=dict(data=1., vdata=1., pde=100., vol=100., bc=100.), fit_v=True, rng_seed=0,
                   n_res=64, n_times=6, n_cells=12, dtype=DTYPE, obs=grid, device=str(device),
                   observation_stats=[stats], init_params=[params], freeze=("initial_c_pchip",),
                   log_every=5000, snapshot_steps=(0, 500))
    start_theta = np.clip(np.asarray(theta0, dtype=np.float64), 1e-5, 1.-1e-5)
    synchronize(device)
    prep = perf_counter() - started
    started = perf_counter()
    fitted, = engine.train_batch(y[None], iota[None], start_theta[None], "cv", [0], **options)
    synchronize(device)
    fit = perf_counter() - started
    if fitted["stopped_by_wall"] or fitted["steps"] != 500 or fitted["evals"] != 500:
        raise ValueError("Experimental PINN did not complete its 500-update schedule")
    snap = fitted["snapshots"]["500"]
    if not np.isfinite([*snap["theta"], snap["c_rmse"], snap["v_rmse"]]).all():
        raise ValueError("Nonfinite experimental PINN result")
    return dict(theta=snap["theta"], theta_start=start_theta.tolist(), fit_s=fit, pinn_preparation_s=prep,
                field_c_rmse_nd=snap["c_rmse"], field_v_rmse_nd=snap["v_rmse"],
                initial_interpolation_max_center_error=float(np.max(np.abs(at_centers-initial))))


def run(device_name, repeats):
    device = torch.device(device_name)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    os.environ["DIFFION_PINN_GRAPHS"] = "1" if device.type == "cuda" else "0"
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    cases = {case_id: load_case(case_id) for case_id in CASES}
    OUT.mkdir(exist_ok=True)
    rows, priors = [], {}
    protocol = dict(input_grid=[290, 151], checkpoints="grid_290x151/gaussian_noisy",
        input_scales="Checkpoint training-set RMS for c−1 and reconstructed v; trained time/current scaling and masks.",
        repeats=repeats, device=hardware, torch_version=str(torch.__version__), tf32=False,
        pinn_schedule="500 joint Adam updates; c and reconstructed v, no anchor. Two 3→44→47→46→1 field networks, original 64 collocation points and 2 Gauss points per bin.",
        pinn_initial="First observed profile is held fixed via PCHIP at bin centers, with constant extensions over the bounding half-bins. This replaces the synthetic field ansatz's uniform c=1 initial profile; same network parameter count, optimizer and loss weights.",
        field_initialization_seed=0, residual_sampler_seed=0)
    for architecture, model in (("fno", "FNO"), ("conv_mlp", "CNN-MLP")):
        for seed in range(3):
            folder = MODEL_BANK / "1_current" / f"seed_{seed}" / architecture
            meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            if meta["dataset"]["dataset_revision"] != "corrected_grid_native_v1":
                raise ValueError(f"Unverified corrected-noise training in {folder}")
            started = perf_counter()
            network = load_checkpoint(folder).to(device)
            synchronize(device)
            load_s = perf_counter() - started
            for case_id, case in cases.items():
                theta, prep, elapsed = infer_case(case, network, device, repeats)
                rows.append(dict(case_id=case_id, method=model, seed=seed, current_count=1, theta=theta.tolist(),
                    inference_s=elapsed, feature_prep_s=prep, fit_s=0., total_s=prep+elapsed,
                    checkpoint_load_s=load_s, training_s=meta["timing"]["training_seconds"], device=hardware,
                    checkpoint=folder.relative_to(HERE).as_posix()+"/best.pt", checkpoint_sha256=meta["checkpoint"]["sha256"],
                    input_sha256=case["input_sha256"], timed="Host-to-device transfer and checkpoint-normalized feature assembly + mean synchronized single-case inference after warm-up. Shared model loading, experimental binning and archived synthetic training excluded."))
                if architecture=="fno" and seed==0:
                    priors[case_id] = theta.tolist()
                    write_json(OUT/"fno_starts.json", priors)
            print(model, seed, "complete", flush=True)
    write_json(OUT/"neural_results.json", dict(protocol=protocol, rows=rows))
    for case_id, case in cases.items():
        parent = next(r for r in rows if r["case_id"] == case_id and r["method"] == "FNO" and r["seed"] == 0)
        result = fit_pinn(case, parent["theta"], device)
        total = parent["total_s"] + result["fit_s"] + result["pinn_preparation_s"]
        rows.append(dict(case_id=case_id, method="Standard PINN", seed=0, current_count=1, **result,
            start="FNO", inference_s=parent["inference_s"], feature_prep_s=parent["feature_prep_s"],
            total_s=total, training_s=parent["training_s"], checkpoint=parent["checkpoint"],
            checkpoint_sha256=parent["checkpoint_sha256"], input_sha256=case["input_sha256"],
            device=hardware, timed="FNO start (feature preparation + warm inference), measured-initial-profile and velocity preparation, and one 500-update synchronized PINN fit including graph capture."))
        write_json(OUT/"neural_results.json", dict(protocol=protocol, rows=rows))
        print(case_id, "Standard PINN", f"{total:.3f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    run(args.device, args.repeats)
