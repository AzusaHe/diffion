"""Write measured-site profiles and common midpoint scores for completed experimental fits."""
import json
import os
from pathlib import Path

from .experimental290_forward import RESULTS, score_theta


def score_numerical_fits():
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[2] / "tmp/expnumba"))
    for source in sorted((RESULTS/"numerical").glob("*.json")):
        fit=json.loads(source.read_text(encoding="utf-8"))
        stem=RESULTS/"forward_profiles"/source.stem
        if stem.with_suffix(".json").exists() and stem.with_suffix(".npz").exists():
            previous=json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
            if previous["input_sha256"]==fit["input_sha256"] and previous["theta"]==fit["theta"]:
                continue
        scored=score_theta(fit["case_id"],fit["theta"],fit["method"]+"__"+fit["start"])
        if scored["input_sha256"]!=fit["input_sha256"] or scored["n_measured"]!=fit["n_measured"]:
            raise ValueError(f"Mismatched scoring observations in {source.name}")
        if fit["method"]!="jax" and abs(scored["fit_rmse_m"]-fit["optimizer_rmse_m"])>1.e-10:
            raise ValueError(f"Common forward score disagrees with derivative-free fit in {source.name}")
        print(f"{source.stem}: {scored['fit_rmse_m']:.6g} M",flush=True)


if __name__=="__main__":
    score_numerical_fits()
