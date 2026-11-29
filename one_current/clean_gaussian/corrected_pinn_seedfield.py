"""Evaluate the original solver-seeded correction at supplied noisy observation times."""
import hashlib
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from physics_fv import simulate


def forward(archive, starts, output, count, input_hash):
    with np.load(starts) as pred, np.load(archive) as data:
        take = np.flatnonzero(data["split"] == "test")[:8]
        ids = data["ids"][take]
        np.testing.assert_array_equal(ids, pred["ids"])
        theta = pred["theta"].astype(float).clip(1e-6, 1-1e-6)
        ions, times, mask, picks = [data[k][take,:count] for k in ("iota","tau","mask","chosen")]
        active = np.flatnonzero(pred["ttt_updates"])
        np.testing.assert_array_equal(active, np.flatnonzero(mask[:,:,1:].any(axis=(1,2))))
    def field(i):
        args = (np.ascontiguousarray(ions[i],dtype=float), np.ascontiguousarray(times[i],dtype=float),
                np.ascontiguousarray(mask[i]))
        return np.where(mask[i][...,None], simulate(theta[i],*args), np.nan)
    field(active[0])  # Warm the original Numba solver outside the measured time.
    fields, elapsed = [], []
    for i in active:
        start = perf_counter()
        simulated = field(i)
        elapsed.append(perf_counter()-start)
        if not np.isfinite(simulated[mask[i]]).all():
            raise ValueError(f"Nonfinite forward field for material {ids[i]}")
        fields.append(simulated)
    temp = output.with_suffix(".tmp.npz")
    np.savez(temp,ids=ids[active],field=fields,elapsed_s=sum(elapsed),per_material_s=elapsed,
             current_indices=picks[active],input_sha256=input_hash,
             initializer_sha256=hashlib.sha256(starts.read_bytes()).hexdigest())
    temp.replace(output)


if __name__ == "__main__":
    source, starts, output, count, sha = sys.argv[1:]
    forward(Path(source),Path(starts),Path(output),int(count),sha)
