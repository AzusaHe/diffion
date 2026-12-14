"""Infer bounded electrolyte transport parameters and velocity with the concentration field frozen."""
import csv
import cProfile  # Load stdlib profile before the benchmark source adds its local profile.py.
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent
sys.path.insert(0, str(PILOT))
from fit import WIDTHS, digest, engine, load_observations, native, write_rows
from one_current.clean_gaussian.pinn_benchmark import statistics
from one_current.pinn_runs.gpu_eval import replayable
from one_current.pinn_runs.single_fit_graph import SingleFitGraphCache

CASES = ROOT / "cases"
FROZEN = PILOT / "lbfgs_continuation"
W = dict(data=1., vdata=1., pde=100., vol=100., bc=100.)
STAGES = ("initial", "Adam", "L-BFGS")
LBFGS = dict(lr=1., max_iter=1, history_size=50, tolerance_grad=1e-7,
             tolerance_change=1e-9, line_search_fn="strong_wolfe")


def tree(p, fn):
    return engine._rebuild(p, iter(fn(x) for x in engine._leaves(p)))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save_csv(path, rows):
    for attempt in range(5):
        try:
            write_rows(path, rows)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.2 * (1 + attempt))


def sobol(mid, k, n, seed, state):
    unit = torch.stack([torch.quasirandom.SobolEngine(2, scramble=True, seed=seed+10*mid+j).draw(n)
                        for j in range(k)]).cuda()
    lo = state["s_lo"]
    return unit[..., 0], state["end_times"][:, None] * (lo + (1-lo)*unit[..., 1]).square()


class Case:
    def __init__(self, mid, k, chosen, data, archived):
        self.mid, self.k = mid, k
        values, (mask, tau, io), sources = data
        self.source = FROZEN/"cases"/f"material_{mid:06d}_{k}current.pt"
        saved = torch.load(self.source, map_location="cpu", weights_only=True)
        assert saved["rows"][-1]["total_iterations"] == 600
        assert sources == saved["settings"]["source_sha256"]
        assert saved["settings"]["chosen"] == chosen[:k].tolist()
        self.c = saved["weights"]
        self.archived = archived
        num = int(mask[:k].sum(1).max())
        self.y = values["gaussian_noisy"][:k, :num]
        self.io = io[:k]
        self.stats = statistics(self.y, self.io, np.broadcast_to(tau[:num], (k,num)))
        self.grid = engine.ObsGrid(np.arange(num), 290, 2)
        self.loss = engine.Losses("cv", torch.float32, "cuda", obs=self.grid, w=W)
        self.loss.use_vdata = True
        self.state = {key: torch.as_tensor(v, dtype=(torch.bool if key in ("mask","vmask") else torch.float32),
                                           device="cuda") for key,v in self.stats.items()}
        assert np.all(self.stats["end_times"]>0)
        self.scores = sobol(mid,k,2048,27641,self.state)
        self.collocation = sobol(mid,k,256,91053,self.state)
        self.lo, self.hi = float(np.nanmin(self.y)), float(np.nanmax(self.y))
        rng = torch.Generator().manual_seed(mid)
        engine.init_mlp(rng, WIDTHS, torch.float32)  # advance identical production c initialization
        self.v0 = engine.init_mlp(rng, WIDTHS, torch.float32)
        self.parent = dict(field_sha256=digest(self.source), source_sha256=sources, current_indices=chosen[:k].tolist())

    def check_frozen(self, p):
        for a,b in zip(engine._leaves(p["c"]),engine._leaves(self.c)):
            assert torch.equal(a.detach().cpu(), b)

    def adam(self, theta, graph_cache):
        params = dict(c=self.c, v=self.v0)
        t0 = time.perf_counter()
        results, trained = engine.train_batch(self.y[None], self.io[None], theta[None], "cv", [self.mid],
            steps=500, lr=1e-3, phi_lr_mult=.1, w=W, rng_seed=0, n_res=64, n_times=6, n_cells=12,
            log_every=5000, dtype=torch.float32, device="cuda", width=WIDTHS[1:-1], depth=3,
            fit_steps=0, fit_v=True, freeze=("c",), obs=self.grid, init_params=[params],
            return_params=True, observation_stats=[self.stats], graph_cache=graph_cache)
        torch.cuda.synchronize()
        seconds = time.perf_counter()-t0
        assert results[0]["steps"] == results[0]["evals"] == 500
        p = tree(trained, lambda a: a[0].detach())
        self.check_frozen(p)
        return p, dict(iterations=500, closure_evaluations=500, stage_seconds=seconds, stop_reason="budget")

    def polish(self, p):
        # Differentiate only velocity weights and the eight transport logits. Spatial/time
        # autodiff still acts on the frozen concentration field inside the native PDE loss.
        c = p["c"]
        variable = tree(dict(v=p["v"], phi=p["phi"]), lambda t:t.clone().detach())
        params = list(engine._leaves(variable))
        def objective(z):
            return self.loss.loss_cv(dict(c=c, **z), self.state, *self.collocation)[0]
        derivative = replayable(torch.func.grad_and_value(objective), "cuda")
        opt = torch.optim.LBFGS(params, **LBFGS)
        steps = calls = 0
        def closure():
            nonlocal calls
            calls += 1
            grads, loss = derivative(variable)
            for q,g in zip(params,engine._leaves(grads)):
                q.grad = g.detach()
            return loss.detach()
        torch.cuda.synchronize()
        tic = time.perf_counter()
        for _ in range(100):
            old = [q.clone() for q in params]
            opt.step(closure)
            if not torch.stack([torch.any(q!=a) for q,a in zip(params,old)]).any().item():
                break
            steps += 1
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-tic
        assert opt.state[params[0]]["func_evals"] == calls
        result = dict(c=c, **variable)
        self.check_frozen(result)
        before, after = float(objective(dict(v=p["v"],phi=p["phi"]))), float(objective(variable))
        assert np.isfinite(after) and after <= before*(1+2e-5), (before,after)
        return result, dict(iterations=steps, closure_evaluations=calls, stage_seconds=elapsed,
                            stop_reason="budget" if steps==100 else "no parameter change",
                            fixed_objective_before=before, fixed_objective_after=after)

    @torch.no_grad()
    def score(self, p, theta_true):
        self.check_frozen(p)
        total, terms = self.loss.loss_cv(p, self.state, *self.scores)
        truth = torch.as_tensor(theta_true, device="cuda", dtype=torch.float32)
        _, oracle = self.loss.loss_cv(dict(p,phi=torch.logit(truth)), self.state, *self.scores)
        record = {name:float(val) for name,val in terms.items()}
        record.update(objective=float(total), physics=sum(record[name] for name in ("pde","vol","bc")))
        record.update({"truth_"+name:float(oracle[name]) for name in ("pde","vol","bc")})
        record["truth_physics"] = sum(record["truth_"+n] for n in ("pde","vol","bc"))
        record["v_rmse_nd"] = np.sqrt(record["vdata"])*1e-3*self.stats["vscale"]
        record["c_rmse_noisy_mM"] = np.sqrt(record["data"])*self.stats["sigma"]*3000
        record["c_rmse_clean_mM"] = float(self.archived["clean_rmse_mM"])
        np.testing.assert_allclose(record["c_rmse_noisy_mM"],self.archived["noisy_rmse_mM"],atol=.002)
        theta = p["phi"].sigmoid().cpu().numpy()
        record.update({f"theta_{j}":float(value) for j,value in enumerate(theta)})
        assert np.isfinite(list(record.values())).all()
        return {key:float(value) for key,value in record.items()}

    def run(self, start, theta, truth, graph_cache):
        dest = CASES/f"material_{self.mid:06d}_{self.k}current_{start}.pt"
        settings = dict(**self.parent, theta0=theta.tolist(), code_sha256=digest(Path(__file__)))
        if dest.exists():
            saved = torch.load(dest,weights_only=True,map_location="cpu")
            assert saved["settings"] == settings
            return saved["rows"]
        initial = dict(c=tree(self.c, lambda a:a.cuda()), v=tree(self.v0,lambda a:a.cuda()),
                       phi=torch.as_tensor(np.log(theta/(1-theta)),device="cuda",dtype=torch.float32))
        adam, info = self.adam(theta, graph_cache)
        final, polish_info = self.polish(adam)
        rows, stages = [], {}
        total_seconds = 0.
        for label,p,log in zip(STAGES,(initial,adam,final),
                               (dict(iterations=0,closure_evaluations=0,stage_seconds=0.,stop_reason="initial"),info,polish_info)):
            total_seconds += log["stage_seconds"]
            stage = self.score(p,truth)
            rows.append(dict(material_id=self.mid,currents=self.k,start=start,stage=label,lo=self.lo,hi=self.hi,
                             **stage,iterations=log["iterations"],closure_evaluations=log["closure_evaluations"],
                             stage_seconds=log["stage_seconds"],total_seconds=total_seconds,stop_reason=log["stop_reason"]))
            stages[label] = dict(v=tree(p["v"],lambda a:a.cpu().detach()), phi=p["phi"].cpu().detach(), **log)
        tmp = dest.with_suffix(".tmp.pt")
        torch.save(dict(settings=settings,stages=stages,rows=rows),tmp)
        os.replace(tmp,dest)
        print(f"{self.mid} k={self.k} {start}: {total_seconds:.1f}s; physics {rows[0]['physics']:.3g} -> "
              f"{rows[1]['physics']:.3g} -> {rows[2]['physics']:.3g}; L-BFGS {polish_info['iterations']} updates",flush=True)
        return rows


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    os.environ["DIFFION_PINN_GRAPHS"]="1"
    CASES.mkdir(parents=True,exist_ok=True)
    with np.load(native.INDEX) as z:
        val=np.flatnonzero(z["split"]=="val")[:8]
        ids,chosen,ions,truth=[z[key][val] for key in ("ids","chosen","iota","theta")]
    with np.load(ROOT/"starts.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        fno={k:z[f"theta{k}"].astype(float) for k in (1,3)}
    old={(int(row["material_id"]),int(row["currents"])):row for row in read_csv(FROZEN/"measurements.csv")
         if row["additional_iterations"]=="500"}
    assert len(old)==16
    protocol=dict(ids=ids.tolist(),current_indices=chosen.tolist(),data="native corrected noisy 290x151; same original valid frames",
        stage="Joint 500 production Adam updates, frozen concentration, fresh production-seeded velocity, 8 material logits.",
        frozen="After 2000 Adam and 600 L-BFGS field-only updates; exact tensor equality verified after both inverse stages.",
        theta_starts="Uniform .5 or corrected-noisy native FNO seed 0, same count of selected currents.",
        adam=dict(lr=.001,theta_lr=.0001,cosine_minimum=.01,points_per_current=64,draw_seed=0),
        lbfgs=dict(**LBFGS,limit=100,salt_volume_points_per_current=256,wall_times_per_current=256,
                   distribution="Scrambled Sobol seed 91053+10*material_id+current_slot; uniform x, sqrt-time weighted"),
        loss_weights=W,anchor_weight=0,derivative_observation_weight=0,
        independent_score="2048 Sobol per current (seed 27641+10*material ID+slot); first 256 times at both walls. Same points for initial, Adam, L-BFGS and true-theta substitution.",
        scoring="No clean c or true theta in optimizer. Noisy observed concentration bounds retained per material and current count.",
        times="Per-arm training wall seconds, including optimizer and any CUDA graph setup, excluding evaluation and field preparation. No upstream c/FNO costs included.",
        data_index_sha256=digest(native.INDEX),fno_sha256=digest(ROOT/"starts.npz"),
        solver_sha256=digest(Path(engine.__file__)),code_sha256=digest(Path(__file__)),torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),dtype="float32",tf32=False)
    (ROOT/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8")
    rows=[]
    graph_cache=SingleFitGraphCache(max_graphs=2)
    for i,mid_np in enumerate(ids):
        mid=int(mid_np); data=load_observations(mid,chosen[i],ions[i])
        for k in (1,3):
            case=Case(mid,k,chosen[i],data,{q:float(old[mid,k][q]) for q in ("clean_rmse_mM","noisy_rmse_mM")})
            for start,theta in (("center",np.full(8,.5)),("fno",np.clip(fno[k][i],1e-5,1-1e-5))):
                rows.extend(case.run(start,theta,truth[i],graph_cache))
                save_csv(ROOT/"measurements.csv",rows)
    assert len(rows)==96


if __name__=="__main__":
    main()
