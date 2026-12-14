"""Control for the current factor in the new concentration trial function."""
import balance
import baseline
import json
import torch


def scaled(p,x,t,io,tmax,vs=None):
    assert vs is None
    s = baseline.engine._sqrt_time(t,tmax)
    features = torch.stack([2*x-1, 2*s-1, io/5])
    return 1. + s * (io/5.) * baseline.engine._net(p,"c",features)


if __name__=="__main__":
    initial = baseline.engine.c_point
    try:
        baseline.engine.c_point = scaled
        baseline.run("balance_scaled",balance.initialize)
        dest=baseline.ROOT / "balance_scaled"
        baseline.write_rows(dest/"prefit.csv",balance.log)
        protocol=json.loads((dest/"protocol.json").read_text())
        protocol.update(field="Current-scaled tanh alone, integral-balance start",
                        trial_sha256=baseline.digest(baseline.ROOT/"current_control.py"),
                        balance_sha256=baseline.digest(baseline.ROOT/"balance.py"))
        (dest/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    finally:
        baseline.engine.c_point=initial
