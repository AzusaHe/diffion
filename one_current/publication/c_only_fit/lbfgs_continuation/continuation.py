"""Resume the concentration-only fields at their saved 100th L-BFGS update."""
import cProfile  # Resolve the standard library before adding the directory containing profile.py.
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from fit import CASES, HERE, Field, digest, load_observations, native, write_rows
from finish_lbfgs import CONFIG

INTERVAL = 25
LIMIT = 500
OUT = ROOT / "cases"
ORIGINAL_CODE = "233c9bac17b18bc4da7121a1507d6db40a44c8bd586466b8549da621cd48f676"


def retry_file_call(function, *args):
    # Windows readers and OneDrive can briefly lock an otherwise complete file.
    for attempt in range(36):
        try:
            return function(*args)
        except PermissionError:
            if attempt == 35:
                raise
            time.sleep(.2)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def set_weights(model, source):
    with torch.no_grad():
        for old, new in zip(source, model.layers):
            for value, param in zip(old, new):
                param.copy_(value)


def combine():
    curves = [row for path in sorted(OUT.glob("*.csv")) for row in csv_rows(path)]
    if curves:
        retry_file_call(write_rows, ROOT / "measurements.csv", curves)


def fit_case(mid, k, chosen, data):
    name = f"material_{mid:06d}_{k}current"
    parent = CASES / (name + "_lbfgs.pt")
    parent_csv = HERE / "lbfgs_cases" / (name + ".csv")
    old, = csv_rows(parent_csv)
    assert int(old["lbfgs_iterations"]) == 100 and int(old["currents"]) == k and int(old["material_id"]) == mid
    parent_pack = torch.load(parent, weights_only=True, map_location="cpu")
    assert parent_pack["settings"]["configuration"] == CONFIG
    adam_path = CASES / (name + ".pt")
    assert digest(adam_path) == parent_pack["settings"]["parent_sha256"]
    adam = torch.load(adam_path, weights_only=True, map_location="cpu")["settings"]
    assert adam["sources"] == data[2] and adam["chosen"] == chosen[:k].tolist()
    model = Field(mid, k, data)
    set_weights(model, parent_pack["weights"])
    for field, value in model.metrics().items():
        np.testing.assert_allclose(value, float(old[field]), rtol=1e-5, atol=1e-5)
    optimizer = torch.optim.LBFGS(model.params, **CONFIG)
    settings = dict(parent_sha256=digest(parent), source_sha256=data[2], chosen=chosen[:k].tolist(),
                    code_sha256=digest(Path(__file__)), original_config=CONFIG, limit=LIMIT)
    path = OUT / (name + ".pt")
    table = OUT / (name + ".csv")
    rows = []
    accepted = attempts = calls = 0
    seconds = 0.
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        previous_code = saved["settings"]["code_sha256"]
        assert previous_code in (ORIGINAL_CODE, settings["code_sha256"])
        assert saved["settings"] == dict(settings, code_sha256=previous_code)
        rows = saved["rows"]
        if rows[-1]["status"] != "running":
            retry_file_call(write_rows, table, rows)
            return
        set_weights(model, saved["weights"])
        optimizer.load_state_dict(saved["optimizer_state"])
        accepted, attempts, calls, seconds = [rows[-1][s] for s in
            ("additional_iterations", "attempted_iterations", "closure_evaluations", "train_seconds")]

    def closure():
        nonlocal calls
        calls += 1
        optimizer.zero_grad(set_to_none=True)
        loss = model.objective()
        loss.backward()
        return loss

    def checkpoint(status):
        metrics = {key: float(v) for key, v in model.metrics().items()}
        with torch.no_grad():
            loss = float(model.objective())
        assert np.isfinite(list(metrics.values())).all() and np.isfinite(loss)
        assert loss <= (rows[-1]["objective"] if rows else float(old["final_objective"])) * (1+1e-5)
        ref_diff = model.verify() if status != "running" else None
        row = dict(material_id=mid, currents=k, additional_iterations=accepted, total_iterations=100+accepted,
                   attempted_iterations=attempts, closure_evaluations=calls, train_seconds=seconds,
                   status=status, objective=loss, **metrics,
                   clean_wall_sse_fraction=.2*(metrics["clean_wall_rmse_mM"]/metrics["clean_rmse_mM"])**2)
        if rows and rows[-1]["additional_iterations"] == accepted:
            rows[-1] = row
        else:
            rows.append(row)
        tmp = path.with_suffix(".tmp.pt")
        torch.save(dict(settings=settings, rows=rows, weights=[[p.detach().cpu() for p in layer]
                    for layer in model.layers], optimizer_state=optimizer.state_dict(),
                    final_reference_max_abs=ref_diff), tmp)
        retry_file_call(os.replace, tmp, path)
        retry_file_call(write_rows, table, rows)
        combine()
        if status != "running" or accepted % 100 == 0:
            print(f"{mid} k={k} +{accepted}: {metrics['clean_rmse_mM']:.4f} mM, {status}",flush=True)

    if not rows:
        checkpoint("running")
    torch.cuda.synchronize()
    tic = time.perf_counter()
    while accepted < LIMIT:
        old_params = [p.detach().clone() for p in model.params]
        optimizer.step(closure)
        attempts += 1
        moved = torch.stack([(a != b).any() for a,b in zip(old_params,model.params)]).any().item()
        accepted += int(moved)
        status = "no parameter change" if not moved else "iteration budget" if accepted == LIMIT else "running"
        if accepted % INTERVAL == 0 or status != "running":
            torch.cuda.synchronize()
            seconds += time.perf_counter()-tic
            assert optimizer.state[model.params[0]]["func_evals"] == calls
            checkpoint(status)
            if status != "running":
                break
            torch.cuda.synchronize()
            tic = time.perf_counter()


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    with np.load(native.INDEX) as z:
        select = np.flatnonzero(z["split"] == "val")[:8]
        ids, chosen, iotas = [z[s][select] for s in ("ids","chosen","iota")]
    base = json.loads((HERE/"protocol.json").read_text())
    assert ids.tolist() == base["ids"] and chosen.tolist() == base["current_indices"]
    assert digest(native.INDEX) == base["splits_sha256"]
    protocol = dict(parent_protocol_sha256=digest(HERE/"lbfgs_protocol.json"), settings=CONFIG,
                    ids=ids.tolist(), device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    tf32=False, interval=INTERVAL, additional_iterations=LIMIT, cumulative_limit=100+LIMIT,
                    objective="Unchanged full-batch concentration loss on the native corrected-noisy measurements.",
                    initialization="Saved weights after 2000 Adam and 100 L-BFGS updates. Prior file contains weights only; the new L-BFGS history starts empty. Within this run the optimizer history is preserved.",
                    scoring="Matched noiseless movie is scored only. Wall equals two 29-bin bands (20% total).",
                    stop="Stop after exhausted budget or a step returns unchanged parameters. Iterations count accepted changes.",
                    timing="Additional synchronized training time excludes scoring, I/O and checkpoints.",
                    code_sha256=digest(Path(__file__)), compatible_first_run_code=ORIGINAL_CODE)
    (ROOT/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n", encoding="utf-8")
    for mid, js, io in zip(ids, chosen, iotas):
        data = load_observations(int(mid), js, io)
        for k in (3,1):
            fit_case(int(mid), k, js, data)
    combine()
    result = csv_rows(ROOT/"measurements.csv")
    assert len({(r["material_id"],r["currents"]) for r in result if r["status"]!="running"}) == 16
    print("Completed all 16 continuations.", flush=True)


if __name__ == "__main__":
    main()
