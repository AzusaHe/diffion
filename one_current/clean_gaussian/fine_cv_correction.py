"""Run one additional correction branch from each saved 375-update field fit."""
import argparse
import hashlib
import json
import os
import time
from itertools import product

import numpy as np
import torch

from . import fine_cv_pinn as cv
from .fine_df_data import COUNTS, DOMAINS, HERE, write_json, write_npz
from .pinn_benchmark import DTYPE, engine
from one_current.pinn_runs.single_fit_graph import SingleFitGraphCache


WEIGHT = .01
METHOD = "correction_w001"
UPDATES = 500
SPLIT = 375
CORRECTION = 125
MATERIALS = 300
BASE = cv.result_directory(cv.DOUBLE_WIDTHS, UPDATES, MATERIALS)
DEST = HERE / "fine_cv_correction_w001_results"


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_base(mid, domain, count, start):
    path = cv.field_file(mid, domain, count, start, cv.DOUBLE_WIDTHS, UPDATES, MATERIALS)
    pack = torch.load(path, map_location="cpu", weights_only=True)
    if pack["id"] != mid or tuple(pack["hidden_widths"]) != cv.DOUBLE_WIDTHS or pack["total_updates"] != UPDATES:
        raise ValueError(f"Incompatible base checkpoint {path}")
    return path, pack


def fit(mid, domain, count, start, graph_cache=None):
    base_path = cv.field_file(mid, domain, count, start, cv.DOUBLE_WIDTHS, UPDATES, MATERIALS)
    path = DEST / "checkpoints" / base_path.name
    parent_hash = file_hash(base_path)
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (saved["weight"], saved["id"], saved["data_domain"], saved["currents"], saved["start"],
            saved["shared_base_sha256"], saved["branch_updates"]) != (WEIGHT, mid, domain, count, start, parent_hash, CORRECTION):
            raise ValueError(f"Incompatible saved correction in {path}")
        assert set(saved["shots"]) == {0, CORRECTION}
        assert cv.digest(saved["shots"][0]["params"]) == saved["correction_initial_hash"]
        return False

    _, parent = load_base(mid, domain, count, start)
    y, ions, chosen, stats = cv.observation(mid, domain, count)
    expected = np.full(8, .5) if start == "center" else cv.starts(domain, count, MATERIALS)[cv.material_rows()[mid]]
    np.testing.assert_array_equal(parent["theta0"], expected)
    np.testing.assert_array_equal(parent["current_indices"], chosen)
    np.testing.assert_array_equal(parent["n_valid"], stats["mask"].sum(axis=1))
    base = parent["base"]
    midpoint = base["shots"][SPLIT]
    correction = base["correction"]  # train_batch independently stacks its unbatched inputs.
    if cv.digest(correction) != base["initial_hash"]:
        raise ValueError(f"Invalid saved additive initialization for material {mid}")
    common_hash = parent["correction_w1"]["initial_hash"]
    for method in ("correction_w1", "correction_w100"):
        assert parent[method]["initial_hash"] == cv.digest(parent[method]["shots"][0]["params"]) == common_hash

    grid = engine.ObsGrid(np.arange(y.shape[1]), 290, 2)
    shots = {}
    def capture(step, params, info):
        cv.verify_networks(params, cv.DOUBLE_WIDTHS)
        if step == 0 and cv.digest(params) != common_hash:
            raise ValueError(f"The initialized branch differs from the two reference branches for material {mid}")
        shots[step] = dict(params=params, theta=info["theta"][0].tolist(), c=float(info["c_rmse"][0]),
                           v=float(info["v_rmse"][0]), elapsed=time.perf_counter()-clock)

    counters = graph_cache.stats() if graph_cache is not None else {}
    clock = time.perf_counter()
    rows = engine.train_batch(
        y[None], ions[None], np.asarray(midpoint["theta"], dtype=np.float64)[None], "cv", [mid],
        width=cv.DOUBLE_WIDTHS, depth=3, dtype=DTYPE, device="cuda", obs=grid, observation_stats=[stats],
        n_res=64, n_times=6, n_cells=12, log_every=5000, fit_v=True, spatial_derivative_weight=0.,
        lbfgs_iters=0, fit_lbfgs_iters=0, steps=CORRECTION, lr=1.e-3, phi_lr_mult=1.,
        rng_seed=0, init_params=[correction], freeze=("c","v","ms"),
        w=dict(data=WEIGHT, vdata=1., pde=1., vol=1., bc=1.), snapshot_steps=(0,CORRECTION),
        snapshot_callback=capture, graph_cache=graph_cache)
    torch.cuda.synchronize()
    wall = time.perf_counter()-clock
    if rows[0]["stopped_by_wall"] or rows[0]["steps"] != CORRECTION or rows[0]["evals"] != CORRECTION or set(shots) != {0,CORRECTION}:
        raise RuntimeError(f"Incomplete correction schedule for material {mid}")
    for shot in shots.values():
        if not np.isfinite([shot["c"], shot["v"], *shot["theta"]]).all():
            raise ValueError(f"Nonfinite fitted correction for material {mid}")
    for key in ("c", "v", "ms"):
        assert cv.digest(shots[0]["params"][key]) == cv.digest(shots[CORRECTION]["params"][key])
    np.testing.assert_allclose([shots[0]["c"], shots[0]["v"]], [midpoint["c"], midpoint["v"]], rtol=1e-5, atol=1e-6)
    saved = dict(format_version=1, id=mid, data_domain=domain, currents=count, start=start,
                 current_indices=chosen.tolist(), theta0=expected.tolist(), geometry=list(cv.DOUBLE_WIDTHS),
                 checkpoint_updates=[SPLIT,UPDATES], weight=WEIGHT, shared_base_sha256=parent_hash,
                 shared_base_file=f"../{BASE.name}/checkpoints/{base_path.name}",
                 shared_base_parameter_hash=cv.digest(midpoint["params"]), correction_initial_hash=common_hash,
                 shots=shots, branch_updates=CORRECTION, branch_wall_s=wall,
                 shared_stage1_s=base["stage1_s"], correction_setup_s=base["setup_s"],
                 mean_c=parent["mean_c"], vscale=parent["vscale"],
                 base_execution=base.get("execution","separate_graph"),
                 final_execution="reused_graph" if graph_cache is not None else "separate_graph")
    if graph_cache is not None:
        saved["graph_stats"] = {k:v-counters[k] for k,v in graph_cache.stats().items()}
    cv.save_pack(path, saved)
    return True


def aggregate(domain, count, start):
    reference = BASE / f"{domain}__{count}__correction_w1_{start}"
    with np.load(reference.with_suffix(".npz")) as archive:
        common = ("ids", "theta0", "theta375", "lo", "hi", "current_indices", "valid_frames", "updates375",
                  "total_updates", "c_rmse0", "v_rmse0", "c_rmse375", "v_rmse375", "correction_setup_s",
                  "base375_hash", "correction_initial_hash", "base_execution", "reused_from_eight")
        arr = {key:archive[key] for key in common}
        arr["shared_stage1_s"] = archive["stage1_s"]
    np.testing.assert_array_equal(arr["ids"], cv.material_ids(MATERIALS))
    endpoints = []
    for index, mid in enumerate(arr["ids"]):
        name = f"{domain}__{count}__{start}__{mid:06d}.pt"
        pack = torch.load(DEST/"checkpoints"/name, map_location="cpu", weights_only=True)
        assert pack["weight"] == WEIGHT and pack["start"] == start and pack["id"] == mid
        assert pack["shared_base_sha256"] == file_hash(BASE/"checkpoints"/name)
        assert arr["base375_hash"][index] == pack["shared_base_parameter_hash"]
        assert arr["correction_initial_hash"][index] == pack["correction_initial_hash"] == cv.digest(pack["shots"][0]["params"])
        assert arr["shared_stage1_s"][index] == pack["shared_stage1_s"] and arr["correction_setup_s"][index] == pack["correction_setup_s"]
        final = pack["shots"][CORRECTION]
        endpoints.append(dict(theta=final["theta"], c_rmse=final["c"], v_rmse=final["v"],
                              c_rel_rmse=final["c"]/pack["mean_c"], v_rel_rmse=final["v"]/pack["vscale"],
                              stage2_s=pack["branch_wall_s"], final_execution=pack["final_execution"]))
    arr.update({k:np.asarray([r[k] for r in endpoints]) for k in endpoints[0]})
    arr["stage1_s"] = arr["shared_stage1_s"] + arr["correction_setup_s"]
    arr["elapsed_s"] = arr["stage1_s"] + arr["stage2_s"]
    arr["correction_weight"] = np.full(MATERIALS, WEIGHT)
    arr["new_updates"] = np.full(MATERIALS, CORRECTION)
    arr["reused_base_updates"] = np.full(MATERIALS, SPLIT)
    stem = DEST / f"{domain}__{count}__{METHOD}_{start}"
    write_npz(stem.with_suffix(".npz"), **arr)
    meta = json.loads(reference.with_suffix(".json").read_text())
    meta.update(method=METHOD, base_source=BASE.name, correction_data_weight=WEIGHT,
                correction_updates=CORRECTION, new_updates=CORRECTION, reused_base_updates=SPLIT,
                stage1_s=float(arr["stage1_s"].sum()), stage2_s=float(arr["stage2_s"].sum()), test_s=float(arr["elapsed_s"].sum()),
                timing="stage1_s includes the archived 375-update base and archived correction setup; stage2_s is the new 125-update branch time.",
                historical_pilot_mask="reused_from_eight describes the base checkpoint only; all endpoints are new.")
    write_json(stem.with_suffix(".json"), meta)


def run(domains,counts,starts_requested):
    os.environ["DIFFION_PINN_GRAPHS"] = "1"
    if not torch.cuda.is_available():
        raise RuntimeError("The benchmark requires a CUDA GPU")
    torch.manual_seed(0)
    torch.set_num_threads(2)
    ids=cv.material_ids(MATERIALS)
    meta=json.loads((BASE/"protocol.json").read_text())
    if meta["material_ids"]!=list(ids) or meta["total_updates"]!=UPDATES or meta["field_widths"]!=[3,*cv.DOUBLE_WIDTHS,1]:
        raise ValueError("Prior campaign protocol differs")
    (DEST/"checkpoints").mkdir(exist_ok=True, parents=True)
    write_json(DEST/"protocol.json",dict(meta,methods=[METHOD],domains=list(domains),currents=list(counts),starts=list(starts_requested),
                                     torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                                     correction_weights=[WEIGHT],new_updates=CORRECTION,reused_base_updates=SPLIT,
                                     base_source=BASE.name,correction="Fit additive c/v networks and theta from shared initialization for 125 Adam updates. Freeze base fields and scales. c/v observation weight 0.01, physics weights 1.",
                                     timing="Per-row stage1_s reuses the measured 375-update base and original additive-net initialization cost. stage2_s is new branch wall time."))
    cache=SingleFitGraphCache()
    for mid in ids:
        for count,domain,start in product(counts,domains,starts_requested):
            fit(mid,domain,count,start,cache)
        print(f"Finished material {mid}",flush=True)
    for domain,count,start in product(domains,counts,starts_requested):
        aggregate(domain,count,start)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domains",nargs="+",choices=DOMAINS,default=["clean"])
    parser.add_argument("--currents",nargs="+",type=int,choices=COUNTS,default=COUNTS)
    parser.add_argument("--starts",nargs="+",choices=cv.STARTS,default=cv.STARTS)
    args=parser.parse_args()
    run(args.domains,args.currents,args.starts)
