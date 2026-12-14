"""Polish each 2,000-update Adam field using limited-memory BFGS on the same noisy c observations."""
import csv
import json
import os
import time

import numpy as np
import torch

from fit import CASES, HERE, STEPS, Field, digest, load_observations, native, write_rows

MAX_ITER = 100
CONFIG = dict(lr=1., max_iter=1, history_size=50, tolerance_grad=1.e-7,
              tolerance_change=1.e-9, line_search_fn="strong_wolfe")


def polish(mid, k, chosen, data):
    name = f"material_{mid:06d}_{k}current"
    parent = CASES/(name+".pt")
    weights = CASES/(name+"_lbfgs.pt")
    out = HERE/"lbfgs_cases"/(name+".csv")
    settings = dict(script_sha256=digest(__file_path__), parent_sha256=digest(parent),
                    max_iter=MAX_ITER, configuration=CONFIG)
    if weights.exists() and out.exists():
        assert torch.load(weights, map_location="cpu", weights_only=True)["settings"] == settings
        return
    saved = torch.load(parent,map_location="cpu",weights_only=True)
    assert saved["settings"]["sources"] == data[2] and saved["settings"]["chosen"] == chosen[:k].tolist()
    with parent.with_suffix(".csv").open(newline="") as f:
        adam, = [r for r in csv.DictReader(f) if int(r["step"])==STEPS]
    model = Field(mid,k,data)
    with torch.no_grad():
        for layers, old in zip(model.layers,saved["weights"][STEPS]):
            for p, val in zip(layers,old):
                p.copy_(val)
        start = float(model.objective())
    previous = model.metrics()
    for key,value in previous.items():
        np.testing.assert_allclose(float(adam[key]),value,atol=1.e-5,rtol=1.e-5)
    opt = torch.optim.LBFGS(model.params, **CONFIG)
    evaluations = 0
    def closure():
        nonlocal evaluations
        evaluations += 1
        opt.zero_grad(set_to_none=True)
        value = model.objective()
        value.backward()
        return value
    accepted = 0
    torch.cuda.synchronize()
    tic=time.perf_counter()
    for i in range(MAX_ITER):
        # A single optimizer with continuous curvature history; count updates that change weights.
        old = [v.detach().clone() for v in model.params]
        opt.step(closure)
        changed = torch.stack([(a!=b).any() for a,b in zip(old, model.params)]).any().item()
        if not changed:
            break
        accepted += 1
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-tic
    with torch.no_grad():
        end = float(model.objective())
    assert np.isfinite(end) and end <= start*(1+1.e-5) and evaluations > 0
    verify_error = model.verify()
    result = model.metrics()
    assert all(np.isfinite(v) for v in result.values())
    state = opt.state[model.params[0]]
    row = dict(material_id=mid,currents=k,optimizer="L-BFGS",initial_step=STEPS,
               lbfgs_iterations=accepted,attempted_iterations=i+1,closure_evaluations=evaluations,
               stop_reason="iteration budget" if accepted==MAX_ITER else "no parameter change",
               initial_objective=start,final_objective=end,initial_noisy_rmse_mM=previous["noisy_rmse_mM"],
               initial_clean_rmse_mM=previous["clean_rmse_mM"],**result,train_seconds=elapsed,
               adam_seconds=float(adam["train_seconds"]),total_train_seconds=elapsed+float(adam["train_seconds"]),
               valid_frames=adam["valid_frames"],n_bins_scored=adam["n_bins_scored"])
    assert state["func_evals"] == evaluations
    tmp = weights.with_suffix(".tmp.pt")
    torch.save(dict(settings=settings,weights=[[v.detach().cpu() for v in a] for a in model.layers],
                    final_reference_max_abs=verify_error),tmp)
    os.replace(tmp,weights)
    write_rows(out,[row])
    print(f"{name} L-BFGS {accepted} updates, {evaluations} calls, "
          f"{row['initial_noisy_rmse_mM']:.2f} -> {row['noisy_rmse_mM']:.2f} mM in {elapsed:.1f}s",flush=True)


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    (HERE/"lbfgs_cases").mkdir(exist_ok=True)
    with np.load(native.INDEX) as z:
        val = np.flatnonzero(z["split"]=="val")[:8]
        ids, js, ios=[z[key][val] for key in ("ids","chosen","iota")]
    assert all((CASES/f"material_{mid:06d}_{k}current.pt").is_file() for mid in ids for k in (1,3))
    protocol=dict(initialization="Independent 2000-update Adam checkpoint for each case.",
                  optimizer="PyTorch L-BFGS with continuous curvature history and strong-Wolfe line search.",
                  implementation="At most 100 calls to step(max_iter=1) on the same optimizer. Stop after a step leaves parameters unchanged. Includes one fresh closure at the beginning of each iteration.",
                  settings=CONFIG,limit=MAX_ITER,script_sha256=digest(__file_path__),
                  inherited_protocol_sha256=digest(HERE/"protocol.json"),
                  timing="train_seconds is additional synchronized optimizer wall time, excluding setup/reference checks. total_train_seconds includes Adam time.")
    (HERE/"lbfgs_protocol.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8")
    for mid, chosen, io in zip(ids,js,ios):
        data=load_observations(int(mid),chosen,io)
        for k in (3,1):
            polish(int(mid),k,chosen,data)
            rows=[]
            for file in sorted((HERE/"lbfgs_cases").glob("*.csv")):
                with file.open(newline="") as f:
                    rows.extend(csv.DictReader(f))
            write_rows(HERE/"lbfgs_measurements.csv",rows)
    assert len(rows)==len(ids)*2


if __name__=="__main__":
    from pathlib import Path
    __file_path__=Path(__file__)
    main()
