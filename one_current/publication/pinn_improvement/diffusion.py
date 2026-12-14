"""Factorial comparison: with and without the integral fit and diffusion profile.

Run baseline.py and balance.py for the two original-field controls.
This script implements the two new trial-field fits, leaving production
modules on disk unchanged. The profile depends on current material logits.
"""
import balance
import json
import math
import numpy as np
import torch
import baseline

engine = baseline.engine
ALPHA0 = float(balance.alpha(np.array(1.)))
N = 12


def profile(x,t,d):
    """Constant-coefficient unit-gradient slab response, with a decaying tail.

    Keep the exact steady profile and use one relaxation rate for all modes
    omitted from the transient. Both the initial condition and the spatial
    mean are exact up to floating point error.
    """
    frequencies = torch.arange(1,2*N,2, device=x.device, dtype=x.dtype) * math.pi
    lam = frequencies**2
    decay_tail = torch.exp(-((2*N+1)*math.pi)**2*d*t)
    terms = 4 * torch.cos(x*frequencies) / lam
    response = (.5-x)*(1-decay_tail) - (terms*(torch.exp(-lam*d*t)-decay_tail)).sum()
    return response


def concentration(p,x,t,io,tmax,vs=None):
    assert vs is None
    a,b = torch.sigmoid(p["phi"]).split(4)
    def at_one(z):
        return .125 * (z[0] + 3*z[1] + 3*z[2] + z[3])
    d = .1 * torch.exp(math.log(20.) * at_one(a))
    gain = 1.25 * (1 - at_one(b)) / (d * ALPHA0)
    s = engine._sqrt_time(t,tmax)
    features = torch.stack([2*x-1, 2*s-1, io/5])
    return 1. + io * gain * profile(x,t,d) + s * (io/5.) * engine._net(p,"c",features)


def run():
    original=engine.c_point
    try:
        engine.c_point=concentration
        for name, callback in [("balance_diffusion",balance.initialize),("fno_diffusion",None)]:
            balance.log.clear()
            baseline.run(name, callback)
            dest=baseline.ROOT / name
            if callback:
                baseline.write_rows(dest/"prefit.csv",balance.log)
            protocol=json.loads((dest/"protocol.json").read_text())
            protocol.update(field="Linearized slab plus current-scaled tanh residual, trainable theta in both terms",
                            modes=N,alpha0=ALPHA0,trial_sha256=baseline.digest(baseline.ROOT/"diffusion.py"),
                            balance_sha256=baseline.digest(baseline.ROOT/"balance.py") if callback else None)
            (dest/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    finally:
        engine.c_point=original


if __name__=="__main__":
    run()
