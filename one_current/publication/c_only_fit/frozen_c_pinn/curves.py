"""Render each validation material's recovered transport curves on its observed concentration range."""
import base64
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
STAGES = ("initial", "Adam", "L-BFGS")


def coefficients(row, prefix):
    return np.array([float(row[f"{prefix}_{i}"]) for i in range(8)])


def profile(coeffs, b):
    return np.exp(np.log(20) * (b @ coeffs[:4])), -.25 + 1.25 * (b @ coeffs[4:])


def build_case(rows):
    start, adam, end = [rows[s] for s in STAGES]
    truth = coefficients(start, "truth")
    lo = max(0., float(start["lo"]))
    hi = min(2., float(start["hi"]))
    assert hi > lo
    cn = np.linspace(lo, hi, 301)
    u = cn / 2
    basis = np.stack(((1-u)**3, 3*u*(1-u)**2, 3*u*u*(1-u), u**3), axis=1)
    d_truth, t_truth = profile(truth, basis)
    fig, panels = plt.subplots(1, 2, figsize=(10.5, 4.25))
    fig.subplots_adjust(left=.085, right=.98, bottom=.18, top=.78, wspace=.25)
    stages = (("True", truth, "#172d35", "-", 2.9), ("Start", coefficients(start, "theta"), "#976b35", ":", 2.2),
              ("Adam", coefficients(adam, "theta"), "#9b4f7c", "--", 2.0),
              ("Adam + L-BFGS", coefficients(end, "theta"), "#087869", "-", 1.9))
    table = []
    for i, (label, coeffs, color, style, width) in enumerate(stages):
        d,tplus = profile(coeffs, basis)
        for ax, curve in zip(panels,(d,tplus)):
            ax.plot(3*cn, curve, style, color=color, lw=width, label=label)
        if i:
            score = (start,adam,end)[i-1]
            np.testing.assert_array_equal(truth, coefficients(score, "truth"))
            actual = (100*np.linalg.norm(d-d_truth)/np.linalg.norm(d_truth), np.mean((tplus-t_truth)**2)**.5)
            np.testing.assert_allclose(actual, [float(score["D_rel_L2_pct"]),float(score["t_RMSE"])], rtol=1e-7, atol=1e-9)
        table.append([label, *[f"{z:.4f}" for z in coeffs]])
    for ax,title in zip(panels,("Diffusivity D (10⁻¹² m²/s)","Transference number t₊")):
        ax.set(xlim=(3*lo,3*hi), xlabel="Concentration (mol/L)")
        ax.set_title(title,loc="left",fontsize=12,weight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#dbe4e1",lw=.7)
    fig.legend(*panels[0].get_legend_handles_labels(), ncol=4, loc="upper center",
               bbox_to_anchor=(.5,.997), frameon=False)
    output = io.BytesIO()
    fig.savefig(output, format="svg", facecolor="white")
    plt.close(fig)
    return {"picture":"data:image/svg+xml;base64," + base64.b64encode(output.getvalue()).decode(),
            "table":table}


def main():
    groups = {}
    with (OUT/"material_scores.csv").open(encoding="utf-8-sig",newline="") as fp:
        for row in csv.DictReader(fp):
            key = f'{int(row["material_id"])}|{int(row["currents"])}|{row["start"]}'
            assert row["stage"] not in groups.setdefault(key, {})
            groups[key][row["stage"]] = row
    assert len(groups)==32 and all(set(group)==set(STAGES) for group in groups.values())
    ids = sorted({int(key.split("|")[0]) for key in groups})
    versions = {key:build_case(group) for key,group in groups.items()}
    html = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Recovered transport curves by material</title><style>
*{box-sizing:border-box}body{font:16px/1.55 system-ui,sans-serif;color:#1f3439;background:#f6f9f8;margin:0}
main{max-width:1060px;margin:auto;padding:35px 27px 60px}h1{font-size:clamp(27px,4vw,44px);margin:12px 0 3px;line-height:1.15}h2{font-size:21px;margin:23px 0 5px}a{color:#086b62}p{max-width:83ch;margin:6px 0 14px}
.controls{display:flex;flex-wrap:wrap;gap:16px;margin:18px 0 13px}label{font-weight:650;display:grid;gap:4px}select{font:inherit;border:1px solid #8ea4a0;border-radius:4px;padding:4px 16px;background:white}
img{width:100%;display:block;border:1px solid #d4e0dc;background:white}.scroll{overflow:auto}table{font:14px system-ui,sans-serif;border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums;background:white}th,td{padding:8px;border-bottom:1px solid #d4e1dd;white-space:nowrap}
th:first-child{text-align:left}thead{background:#e7f0ed}</style></head><body><main>
<a href="results.html">← Cohort results</a><h1>Recovered transport curves by material</h1>
<p>Each panel covers the concentrations observed in the selected corrected-noisy movie, within the model’s 0–6 mol/L domain. The true curves provide the synthetic reference.</p>
<div class="controls"><label>Validation material<select id="mat">OPTIONS</select></label><label>Currents<select id="curr"><option>1</option><option>3</option></select></label>
<label>Parameter start<select id="start"><option value="fno">FNO</option><option value="center">Center</option></select></label></div>
<img id="picture" alt="Diffusivity and transference versus observed concentration">
<h2>Normalized coefficients</h2><p>Four cubic Bernstein coefficients describe log diffusivity and four describe transference. Each coefficient ranges from 0 to 1.</p>
<div class="scroll"><table><thead><tr><th scope="col">Stage</th><th>D₁</th><th>D₂</th><th>D₃</th><th>D₄</th><th>t₁</th><th>t₂</th><th>t₃</th><th>t₄</th></tr></thead><tbody id="values"></tbody></table></div>
<p><a href="material_scores.csv">Full precision scores and coefficients</a></p></main>
<script>const cases=CASES;const fields=['mat','curr','start'].map(x=>document.getElementById(x));
function update(){const result=cases[fields.map(x=>x.value).join('|')];const img=document.getElementById('picture');img.src=result.picture;
 img.alt='Curves for material '+fields[0].value+', '+fields[1].value+' current(s), '+fields[2].value+' start';
 const body=document.getElementById('values');body.replaceChildren();
 for(const row of result.table){const tr=document.createElement('tr');row.forEach((v,i)=>{const cell=document.createElement(i?'td':'th');cell.textContent=v;tr.append(cell);});body.append(tr);}}
fields.forEach(f=>f.addEventListener('change',update));update();</script></body></html>"""
    html = html.replace("OPTIONS","".join(f"<option>{mid}</option>" for mid in ids))
    (OUT/"curves.html").write_text(html.replace("CASES",json.dumps(versions,separators=(",",":"))),encoding="utf-8")


if __name__=="__main__":
    main()
