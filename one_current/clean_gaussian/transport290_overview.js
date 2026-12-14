// The overview always uses the same first 300 held-out materials in both domains.
function transportOverview() {
    const study = DB.transport290 || {};
    const rows = (study.rows || []).filter(row => row.subsets?.["300"]?.n === 300);
    const domains = [["clean", "Clean observations"], ["gaussian_noisy", "Corrected Gaussian noise"]];
    const currents = [1, 3];
    const score = row => row.subsets["300"];
    const tripleMedian = (group, field) => median(group.map(row => score(row)[field]));
    const within = (group, domain, k) => group.filter(row => row.domain === domain && row.currents === k);
    const inverse = rows.filter(row => row.experiment === "Derivative inputs");
    const adaptation = rows.filter(row => row.experiment === "TTT" && row.seed === 0);
    const pinn = rows.filter(row => row.experiment === "PINN" && row.seed === 0);
    const complete = [];
    for (const [domain] of domains) for (const k of currents) for (const arch of ["fno", "conv_mlp"]) {
        const group = within(inverse, domain, k).filter(row => row.architecture === arch);
        if (group.length === 3 && [0,1,2].every(seed => group.some(row => row.seed === seed))) {
            complete.push({arch, lowerD:tripleMedian(group, "D") < tripleMedian(group, "baseline_D"),
                lowerT:tripleMedian(group, "t") < tripleMedian(group, "baseline_t")});
        }
    }
    const fno = complete.filter(group => group.arch === "fno");
    const mlp = complete.filter(group => group.arch === "conv_mlp");
    const titleText = fno.length === 4 && fno.every(group => group.lowerD && group.lowerT)
        ? "Observation derivatives lowered both FNO errors in all four settings"
        : "Transport-property recovery on 300 matched materials";
    const direction = (worse, n) => worse === n ? "in every comparison" : "in " + worse + " of " + n + " comparisons";
    const tttBothHigher = adaptation.filter(row => score(row).D > score(row).baseline_D && score(row).t > score(row).baseline_t).length;
    let findings = "";
    if (fno.length === 4) {
        if (fno.every(group => group.lowerD && group.lowerT)) {
            findings += 'The Fourier neural operator (FNO) comparison covers clean and corrected Gaussian observations at one and three currents. '+
                'Each setting compares median errors across three seed-matched models. ';
        } else {
            findings += 'Derivative inputs lowered FNO diffusivity error in '+fno.filter(group=>group.lowerD).length+
                ' of four settings and transference-number error in '+fno.filter(group=>group.lowerT).length+' of four. ';
        }
    }
    if (mlp.length === 4) findings += 'For the CNN-MLP, derivatives lowered diffusivity error in '+mlp.filter(group=>group.lowerD).length+
            ' of 4 settings and transference-number error in '+mlp.filter(group=>group.lowerT).length+' of 4. ';
    if (complete.length) findings += '<a href="#inverse-derivatives">Compare derivative inputs by seed</a>.';
    const style = `<style>
        .transport-overview{--ov-line:var(--report-line,var(--line,#cbd9d4));--ov-muted:var(--report-muted,var(--mute,#4c6667))}
        .transport-overview h2{max-width:34ch;text-wrap:balance}
        .transport-overview p{max-width:95ch;margin:.55rem 0;line-height:1.5}
        .transport-overview .ov-intro{max-width:91ch}
        .transport-overview .ov-section{margin-top:1.6rem}
        .transport-overview .ov-section>h3{margin:0 0 .35rem}
        .transport-overview .ov-matrices{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1.2rem;margin:.8rem 0}
        .transport-overview .ov-matrix{min-width:0;border:1px solid var(--ov-line);border-radius:5px;overflow:hidden}
        .transport-overview .ov-matrix h4{font-size:1rem;margin:0;padding:.65rem .7rem;background:var(--report-soft,var(--tint,#e6f2ed))}
        .transport-overview .ov-matrix table{width:100%;border-collapse:collapse;font-size:.85rem;font-variant-numeric:tabular-nums}
        .transport-overview .ov-matrix th,.transport-overview .ov-matrix td{padding:.38rem .6rem;white-space:normal}
        .transport-overview .ov-matrix th:first-child{text-align:left}
        .transport-overview .ov-matrix td,.transport-overview .ov-matrix th:not(:first-child){text-align:right}
        .transport-overview .ov-matrix tbody th{background:transparent;color:inherit;font-size:inherit;font-weight:500}
        .transport-overview .ov-matrix .ov-group th{background:var(--report-soft,var(--tint,#e6f2ed));text-align:left;font-size:.78rem;font-weight:650}
        .transport-overview .ov-score{display:inline-flex;align-items:baseline;justify-content:flex-end;gap:.55em;white-space:nowrap}
        .transport-overview .ov-score b{font-weight:650}
        .transport-overview .ov-score span{color:var(--ov-muted)}
        .transport-overview .ov-note{font-size:.85rem;color:var(--ov-muted)}
        .transport-overview .ov-links,.transport-overview .ov-downloads{display:flex;flex-wrap:wrap;gap:.45rem 1.05rem;margin:.6rem 0}
        @media(max-width:880px){.transport-overview .ov-matrices{grid-template-columns:1fr;gap:.7rem}}
        @media(max-width:500px){.transport-overview .ov-score{align-items:flex-end;flex-direction:column;gap:0}
            .transport-overview .ov-matrix th,.transport-overview .ov-matrix td{padding:.34rem .45rem}}
    </style>`;
    let h = style+'<div class="transport-overview"><h2>'+titleText+'</h2>';
    if (findings) h += '<p class="ov-intro">'+findings+'</p>';
    if (adaptation.length) {
        const cleanCount = adaptation.filter(row=>row.domain==="clean").length;
        h += '<p class="ov-intro"><strong>Test-time training (TTT)</strong> applied 150 conservation-residual updates to each pretrained model. '+
            (adaptation.every(row=>row.n_test>=300 && row.residual_improved===row.n_test)?'The residual fell for every tested material. ':'')+
            'Both median property errors rose relative to the frozen checkpoint '+direction(tttBothHigher,adaptation.length)+
            ' ('+cleanCount+' clean, '+(adaptation.length-cleanCount)+' noisy). <a href="#ttt-290">See adaptation results</a>.</p>';
    }

    if (DB.cross290?.rows.length) {
        h += '<section class="ov-section"><h3>FNO and CNN-MLP · clean ↔ corrected Gaussian transfer</h3>'+
            transferComparison290(300,0)+'<p><a href="#cross-domain-290">Compare training seeds, all 389 materials and same-domain controls</a></p></section>';
    }

    function value(row, baseline = false) {
        if (!row) return '<td aria-label="Result unavailable">—</td>';
        const {D, t, baseline_D, baseline_t} = score(row);
        const d = baseline ? baseline_D : D;
        const tp = baseline ? baseline_t : t;
        return '<td><span class="ov-score"><b>D '+num(d,2)+'%</b><span>t₊ '+num(tp,4)+'</span></span></td>';
    }
    function matrix(domain, name) {
        const derivative = k => within(inverse,domain,k).find(row=>row.architecture==="fno" && row.seed===0);
        const adapted = k => within(adaptation,domain,k).find(row=>row.architecture==="fno");
        const standard = (k,start) => within(pinn,domain,k).find(row=>
            row.method==="standard" && row.start===start && row.anchor===0);
        const entry = (label, pick, baseline=false) => '<tr><th scope="row">'+label+'</th>'+
            currents.map(k=>value(pick(k),baseline)).join("")+'</tr>';
        let table = '<section class="ov-matrix" aria-label="'+name+'"><h4>'+name+'</h4><table><thead><tr>'+
            '<th scope="col">Estimator</th><th scope="col">1 current</th><th scope="col">3 currents</th></tr></thead><tbody>';
        table += entry("Frozen FNO",k=>derivative(k)||adapted(k),true) +
            entry("FNO + TTT",adapted) + entry("Derivative-input FNO",derivative);
        if (pinn.length) {
            table += '<tr class="ov-group"><th colspan="3">After 500 standard PINN updates</th></tr>';
            for (const [start,label] of [["center","Center start"],["fno","FNO start"],["fno_ttt","FNO + TTT start"],
                ["fno_derivatives","Derivative-input FNO start"]]) table += entry(label,k=>standard(k,start));
        }
        return table+'</tbody></table></section>';
    }
    if (rows.length) {
        h += '<section class="ov-section"><h3>One current versus three currents</h3>'+
            '<p>Each cell shows <strong>D(c) relative L₂ error (%)</strong> followed by <strong>t₊(c) RMSE</strong>. '+
            'Lower values indicate better recovery. Each median uses the same 300 materials on the 290 × 151 grid. '+
            'Each estimate is scored over the concentration interval observed at its selected currents.</p>'+
            '<div class="ov-matrices">'+domains.map(([key,name])=>matrix(key,name)).join("")+'</div>'+
            '<p class="report-caption ov-note">The table uses seed 0 to match the PINN starting estimates. '+
            'The one-current measurement is included in the three-current set. Three currents can cover a wider concentration interval. '+
            'A dash marks an unavailable result.</p></section>';
    } else {
        h += '<p>The 290 × 151 summary will appear when a complete 300-material condition is available.</p>';
    }
    const learned = pinn.filter(row=>row.start==="fno" && row.anchor===0 &&
        Number.isFinite(row.center_D_change) && Number.isFinite(row.center_t_change));
    const anchors = pinn.filter(row=>row.anchor===1 && row.reference_policy==="start" &&
        Number.isFinite(row.unanchored_D_change) && Number.isFinite(row.unanchored_t_change));
    if (learned.length || anchors.length) {
        h += '<section class="ov-section"><h3>How much did the PINN starting estimate and anchor matter?</h3>';
        if (learned.length) {
            const both = learned.filter(r=>r.center_D_change < 0 && r.center_t_change < 0).length;
            h += '<p>The pretrained FNO start lowered both errors relative to center in <strong>'+both+' of '+learned.length+
                ' completed comparisons</strong> without anchoring. Center initializes all eight property coefficients at 0.5. '+
                'Each comparison holds the data, current count and 500-update PINN schedule fixed.</p>';
        }
        if (anchors.length) {
            const ds = anchors.map(r=>r.unanchored_D_change), ts = anchors.map(r=>r.unanchored_t_change);
            const baselineFor=r=>pinn.find(b=>b.domain===r.domain&&b.currents===r.currents&&b.method===r.method&&b.start===r.start&&b.anchor===0);
            const paired=anchors.map(r=>[r,baselineFor(r)]).filter(([,b])=>b);
            const lowerD=paired.filter(([a,b])=>score(a).D<score(b).D).length;
            const lowerT=paired.filter(([a,b])=>score(a).t<score(b).t).length;
            h += '<p>Anchoring penalizes movement away from the starting D(c) and t₊(c) curves. Across '+anchors.length+
                ' completed comparisons of α = 1 with α = 0, the median paired change was <strong>'+num(median(ds),3)+
                ' percentage points for D</strong> and <strong>'+num(median(ts),5)+' for t₊ RMSE</strong>. '+
                'Negative values favor anchoring. Each comparison first pairs the 300 materials.</p>'+
                '<p>Comparing the final cohort medians directly, anchoring lowered D error in <strong>'+lowerD+' of '+paired.length+
                '</strong> conditions and t₊ RMSE in <strong>'+lowerT+' of '+paired.length+'</strong>.</p>';
        }
        h += '<p><a href="#transport-290">Compare all PINN starts, correction weights and anchor settings</a>.</p></section>';
    }
    h += '<section class="ov-section"><h3>Explore the benchmark</h3><nav class="report-section-links ov-links" aria-label="Benchmark comparisons">'+
        '<a href="#accuracy">All methods and accuracy</a><a href="#grids">Supervised models by grid size</a>'+
        '<a href="#cross-domain-290">Clean ↔ noise transfer</a><a href="#jax-290">JAX differentiable solver</a>'+
        '<a href="#fine-grid">Bayesian optimization, Nelder–Mead and CMA-ES</a><a href="#cost">Compute cost</a></nav>';
    if (study.summary_csv || study.materials_gz) {
        h += '<div class="ov-downloads">';
        if (study.summary_csv) h += '<button class="export" onclick="revisionDownload(DB.transport290.summary_csv,\'transport290_accuracy_cost.csv\')">Download 290-grid run summaries (CSV)</button>';
        if (study.materials_gz) h += '<button class="export" onclick="transportMaterials()">Download 290-grid material scores (CSV)</button>';
        h += '</div>';
    }
    return h+'</section></div>';
}
