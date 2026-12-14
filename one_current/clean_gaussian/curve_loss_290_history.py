"""Plot the original checkpoint histories and the observed-curve training histories."""
import argparse
import base64
import csv
from html import escape
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "curve_loss_290_results"
DOMAINS = {"clean": "Clean", "gaussian_noisy": "Corrected Gaussian"}
MODELS = {"fno": "FNO", "conv_mlp": "CNN-MLP"}
COLORS = {"Validation": "#006854", "Training": "#c16427"}


def load_series(path, train, val):
    with path.open(encoding="utf-8-sig", newline="") as infile:
        rows = list(csv.DictReader(infile))
    if [int(row["epoch"]) for row in rows] != list(range(1, 101)):
        raise ValueError(f"Expected epochs 1 to 100 in {path}")
    values = np.array([[float(row[key]) for row in rows] for key in (train, val)])
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"Unexpected loss in {path}")
    return values


def figure(old, new):
    with plt.rc_context({"font.size": 10, "svg.fonttype": "none"}):
        fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.5), layout="constrained")
        for axis, data, label in zip(axes, (old, new), ("Coefficient MSE", "Observed-curve loss")):
            epochs = np.arange(1, 101)
            for col, name in enumerate(("Training", "Validation")):
                traces = data[:, col]
                mean = traces.mean(axis=0)
                color = COLORS[name]
                # The positive lower limit is only for display on the logarithmic axis.
                if len(traces) > 1:
                    sd = traces.std(axis=0, ddof=1)
                    lower = np.maximum(mean - sd, traces.min() * 0.5)
                    axis.fill_between(epochs, lower, mean+sd, color=color, alpha=.13)
                axis.plot(epochs, mean, lw=2, color=color, label=name)
            axis.set(xlabel="Epoch", ylabel=label, xlim=(1, 100), yscale="log")
            axis.set_title(label, loc="left", weight="bold")
            axis.grid(which="major", axis="y", color="#d9e2df", lw=.7)
            axis.spines[["right", "top"]].set_visible(False)
            axis.legend(frameon=False, loc="upper right")
        buf = BytesIO()
        fig.savefig(buf, format="svg")
        plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build(allow_partial=False):
    panels, choices = [], []
    for domain, domain_name in DOMAINS.items():
        for k in (1, 3):
            for model, model_name in MODELS.items():
                old, new = [], []
                for seed in range(3):
                    leaf = Path(domain) / f"{k}_current" / f"seed_{seed}" / model
                    folder = OUT / "models" / leaf
                    if allow_partial and not (folder / "manifest.json").is_file():
                        continue
                    old.append(load_series(ROOT / "trained_models/grid_290x151" / leaf / "epochs.csv",
                                           "train_mse", "original_validation_mse"))
                    new.append(load_series(folder / "epochs.csv", "train_loss", "val_loss"))
                if not new:
                    continue
                key = f"{domain}-{k}-{model}"
                name = f"{domain_name} · {k} current{'s' if k == 3 else ''} · {model_name}"
                choices.append(f'<option value="{key}">{name}</option>')
                n = len(new)
                img = figure(np.stack(old), np.stack(new))
                provenance = ("The clean coefficient training trace comes from an independent replay. "
                              "Its validation trace comes from the original training."
                              if domain == "clean" else
                              "The corrected-noisy coefficient histories come from the original training.")
                caption = (f"Both panels use the same {n} paired training seed{'s' if n != 1 else ''}. "
                           "Shading shows one sample standard deviation where at least two seeds are available. "
                           + provenance)
                hidden = " hidden" if panels else ""
                panels.append(f'<section id="{key}"{hidden}><h2>{name}</h2>'
                              f'<img src="data:image/svg+xml;base64,{img}" alt="{escape(name)} loss histories over 100 epochs">'
                              f'<p>{caption}</p></section>')
    if not panels:
        raise ValueError("There are no completed curve-loss training histories to plot.")
    html = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Training histories for the 290 × 151 comparison</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f8faf8;color:#213832;font:16px/1.5 system-ui,sans-serif}
main{max-width:1060px;margin:0 auto;padding:30px 24px 56px}a{color:#006854}
h1{font-size:clamp(1.8rem,4vw,2.7rem);line-height:1.12;margin:.65em 0 .4em}
h2{font-size:1.18rem;margin:1.25em 0 .65em}p{max-width:85ch}
label{display:block;font-weight:640}select{font:inherit;background:white;color:inherit;border:1px solid #8fa59d;border-radius:4px;padding:5px 9px;margin:.35em 0}
img{display:block;width:100%;background:white;border:1px solid #d9e3df}
</style></head><body><main><a href="comparison.html">← Accuracy comparison</a>
<h1>Training and validation loss</h1>
<p>Both objectives use the same model, data split, and 100-epoch schedule within each comparison.
The left axis measures MSE over eight normalized coefficients. The right axis measures
squared fractional relative L2 error in diffusivity plus transference MSE over each material’s observed concentration range.
The objectives have different numerical scales. Use the held-out accuracy comparison to compare models.</p>
<label for="setting">Training condition</label><select id="setting">OPTIONS</select>PANELS
<p>The coefficient-loss training trace evaluates fixed end-of-epoch weights.
The curve-loss training trace averages the samples as their minibatches pass through the optimizer.
Both validation traces use all 156 validation materials at the end of the epoch.
Each model uses the first epoch with its lowest validation objective.</p></main>
<script>const setting=document.getElementById('setting');setting.addEventListener('change',()=>{
 for(const panel of document.querySelectorAll('section')) panel.hidden=panel.id!==setting.value;
});</script></body></html>""".replace("OPTIONS", "".join(choices)).replace("PANELS", "".join(panels))
    temp = OUT / "training_history.tmp"
    temp.write_text(html, encoding="utf-8")
    temp.replace(OUT / "training_history.html")
    return len(panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true")
    print(f"Wrote {build(parser.parse_args().allow_partial)} training-history panels.")
