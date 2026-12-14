"""Fit the production concentration field on native noisy validation movies.

Run fit.py in the project's PyTorch environment. Each material/current count
has its own model. Clean measurements are paired evaluation targets only.
"""
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from one_current.clean_gaussian import pinn290_refinement as native
from one_current.clean_gaussian.pinn_benchmark import engine

WIDTHS = (3, *native.WIDTHS, 1)
STEPS = 2000
CHECKS = (0, 100, 236, 500, 750, 1000, 1250, 1500, 1750, 2000)
WALL = 29
CASES = HERE / "cases"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def load_observations(mid, chosen, index_iota):
    values, sources = {}, {}
    for domain in ("gaussian_noisy", "clean"):
        filename = native.source_files(domain)[mid]
        with np.load(filename) as z:
            assert int(z["material_sample_id"]) == mid
            mask = z["valid_time_mask"][chosen].astype(bool)
            tau = z["tau"].astype(np.float64)
            io = z["iota"][chosen]
            np.testing.assert_array_equal(io, index_iota)
            raw = z["concentration_nd"][chosen]
            assert np.array_equal(np.isfinite(raw).all(-1), mask)
            np.testing.assert_array_equal(z["x_faces_nd"], np.linspace(0, 1, raw.shape[-1]+1))
            if domain == "gaussian_noisy":
                np.testing.assert_array_equal(z["noise_seed"], [20261124, 290, mid])
                assert raw.shape == (3, 151, 290)
                common = mask, tau, io
                values[domain] = raw.astype(np.float64)
            else:
                for a, b in zip(common, (mask, tau, io)):
                    np.testing.assert_array_equal(a, b)
                assert raw.shape == (3, 151, 1160)
                values[domain] = raw.reshape(3,151,290,4).mean(-1, dtype=np.float64)
        sources[domain] = digest(filename)
    return values, common, sources


class Field:
    def __init__(self, mid, k, data):
        values, (mask, tau, io), _ = data
        self.mask = mask[:k]
        self.tau = tau
        self.io = torch.tensor(io[:k], dtype=torch.float32, device="cuda")
        self.noisy_np = values["gaussian_noisy"][:k][self.mask]
        self.clean_np = values["clean"][:k][self.mask]
        self.target = torch.as_tensor(self.noisy_np, device="cuda", dtype=torch.float32)
        self.sigma = torch.tensor(1.e-3 * self.noisy_np.mean(), dtype=torch.float32, device="cuda")
        gen = torch.Generator().manual_seed(mid)
        self.layers = [(w.cuda().requires_grad_(), b.cuda().requires_grad_())
                       for w,b in engine.init_mlp(gen, WIDTHS, torch.float32)]
        self.params = [v for layer in self.layers for v in layer]
        assert sum(p.numel() for p in self.params) == 4546
        self.grid = engine.ObsGrid(np.arange(151), 290, 2)
        xb, self.wb = engine.bin_points(torch.float32, "cuda", self.grid)
        j, jj = np.where(self.mask)
        times = torch.as_tensor(tau[jj], device="cuda", dtype=torch.float32)
        self.tmax = times.max()
        self.s = engine._sqrt_time(times, self.tmax)[:, None]
        cur = self.io[j][:, None].expand(-1, xb.numel())
        position = (2*xb-1).expand_as(cur)
        self.inputs = torch.stack((position, (2*self.s-1).expand_as(cur), cur/5), -1).reshape(-1,3)

    def predict(self):
        a = self.inputs
        for w, b in self.layers[:-1]:
            a = torch.tanh(torch.addmm(b, a, w))
        w, b = self.layers[-1]
        out = torch.addmm(b, a, w).view(self.s.size(0), -1)
        c = 1 + self.s*out
        return (c*self.wb).reshape(-1,290,2).sum(-1)

    def objective(self):
        return (self.predict()-self.target).square().mean()/self.sigma.square()

    @torch.no_grad()
    def verify(self):
        # Independent production bin-average evaluation at the recorded weights.
        ref = engine.Losses("cv", torch.float32, "cuda", obs=self.grid)
        n = self.mask.shape[1]
        state = {"tmax": self.tmax, "iotas": self.io,
                 "times": torch.tensor(np.broadcast_to(self.tau, self.mask.shape).copy(),
                                       device="cuda", dtype=torch.float32)}
        expected = ref.c_observations({"c": self.layers}, state).cpu().numpy()[self.mask]
        actual = self.predict().cpu().numpy()
        np.testing.assert_allclose(actual, expected, rtol=4e-5, atol=6e-6)
        return float(np.abs(actual-expected).max())

    @torch.no_grad()
    def metrics(self):
        prediction = self.predict().cpu().numpy().astype(np.float64)
        result = {}
        for label, target in (("noisy",self.noisy_np),("clean",self.clean_np)):
            square = (prediction-target)**2
            edge = np.concatenate((square[:,:WALL], square[:,-WALL:]), axis=1)
            result[label+"_rmse_mM"] = 3000*np.sqrt(square.mean())
            result[label+"_wall_rmse_mM"] = 3000*np.sqrt(edge.mean())
            result[label+"_interior_rmse_mM"] = 3000*np.sqrt(square[:,WALL:-WALL].mean())
        result["noise_rms_mM"] = 3000*np.sqrt(np.mean((self.noisy_np-self.clean_np)**2))
        return result


def fit(mid, k, chosen, data):
    values, common, sources = data
    stem = CASES / f"material_{mid:06d}_{k}current"
    weights = stem.with_suffix(".pt")
    csvfile = stem.with_suffix(".csv")
    field = Field(mid, k, data)
    reference_error = field.verify()
    settings = dict(material_id=mid,currents=k,chosen=chosen[:k].tolist(),sources=sources,
                    steps=STEPS, widths=WIDTHS, script_sha256=digest(Path(__file__)))
    if weights.is_file() and csvfile.is_file():
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        assert saved["settings"] == settings
        print(f"Verified completed material {mid}, k={k}",flush=True)
        return
    lr = torch.tensor(.001, device="cuda")
    opt = torch.optim.Adam(field.params, lr=lr, fused=True, betas=(.9,.999), eps=1e-8)
    rates = .001*(.01+.99*.5*(1+np.cos(np.pi*np.arange(STEPS)/STEPS)))
    device_rates = torch.tensor(rates, device="cuda", dtype=torch.float32)
    rows, snapshots = [], {}
    seconds = 0.
    def capture(step):
        rows.append(dict(material_id=mid,currents=k,step=step,optimizer="Adam",**field.metrics(),
                         train_seconds=seconds, valid_frames=json.dumps(field.mask.sum(axis=1).tolist()),
                         n_bins_scored=int(field.mask.sum()*290)))
        snapshots[step] = [[v.detach().cpu() for v in layer] for layer in field.layers]
    capture(0)
    torch.cuda.synchronize()
    tic = time.perf_counter()
    for i in range(STEPS):
        lr.copy_(device_rates[i])
        opt.zero_grad(set_to_none=True)
        field.objective().backward()
        opt.step()
        if i+1 in CHECKS:
            torch.cuda.synchronize()
            seconds += time.perf_counter()-tic
            capture(i+1)
            if i+1 in (236, 1000, STEPS):
                print(f"material={mid} k={k} step={i+1} noisy={rows[-1]['noisy_rmse_mM']:.2f} mM elapsed={seconds:.1f}s",flush=True)
            torch.cuda.synchronize()
            tic=time.perf_counter()
    end_reference = field.verify()
    tmp = weights.with_suffix(".tmp.pt")
    torch.save(dict(settings=settings, weights=snapshots,
                    initial_reference_max_abs=reference_error, final_reference_max_abs=end_reference), tmp)
    os.replace(tmp, weights)
    write_rows(csvfile, rows)


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    CASES.mkdir(parents=True,exist_ok=True)
    with np.load(native.INDEX) as z:
        val = np.flatnonzero(z["split"]=="val")[:8]
        assert len(val)==8 and not set(z["ids"][val]) & set(z["ids"][z["split"]=="test"])
        ids, chosen, iotas=[z[key][val] for key in ("ids","chosen","iota")]
    meta=dict(ids=ids.tolist(), current_indices=chosen.tolist(), splits_sha256=digest(native.INDEX),
              decision="First 8 validation materials in stored index order. Train on native corrected Gaussian only.",
              objective="Full native corrected concentration MSE over all valid bins and frames, including t=0, divided by (0.001 mean observed c)^2.",
              architecture=list(WIDTHS), parameters=4546, seed="material ID, production init_mlp",
              optimizer="Adam betas .9/.999, epsilon 1e-8, no weight decay, lr .001 cosine to 1% over 2000 updates",
              error="Concentration is normalized by 3000 mM. Each arm gives per-material RMSE. Wall is outermost 10% on each side.",
              evaluation="Paired clean 1160-cell source averaged into 290 bins for scoring only; train source uses native corrected 290 bins.",
              cost="Synchronized training wall seconds per material, excludes I/O, checkpoint scoring and persistence; shared GPU.",
              torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name(),
              python=platform.python_version(),matmul_tf32=False,score_steps=CHECKS,
              script_sha256=digest(Path(__file__)))
    (HERE/"protocol.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    for mid, js, io in zip(ids,chosen,iotas):
        data=load_observations(int(mid),js,io)
        for k in (3,1):
            fit(int(mid),k,js,data)
            collected=[]
            for path in sorted(CASES.glob("material_*.csv")):
                with path.open(newline="",encoding="utf-8") as f:
                    collected.extend(csv.DictReader(f))
            write_rows(HERE/"measurements.csv",collected)
    assert len(collected)==len(ids)*2*len(CHECKS)
    print("Complete",len(collected),flush=True)


if __name__ == "__main__":
    main()
