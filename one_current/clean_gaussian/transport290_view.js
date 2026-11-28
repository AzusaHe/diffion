function transportRows() {
    return (DB.transport290?.rows || []).filter(row => row.domain === dom());
}

function transportStart(row) {
    const names = {center:"Center", fno:"FNO", fno_ttt:"FNO + TTT", fno_derivatives:"Derivative-input FNO"};
    return names[row.start] || "";
}

function transportFamily(row) {
    return row.experiment === "PINN" ? "PINN refinement" : "Supervised and TTT";
}

function transportPrimary(domain=dom()) {
    const family=byId("family").value;
    return (DB.transport290?.rows || []).filter(r=>r.domain===domain && r.seed===0 && (!family || transportFamily(r)===family));
}

function transportLabel(r) {
    return [r.label,transportStart(r),r.anchor?"α = "+r.anchor+" ("+r.anchor_reference+")":""].filter(Boolean).join(" · ");
}

function transportCost() {
    const rows=transportPrimary();
    if(!rows.length)return "";
    return '<h3>290 × 151 inverse models and PINN refinement</h3>'+
        revisionTable(["Method and start","Currents","Materials","Shared training","Validation search","Start/material","Final stage/material","Pipeline/material"],
            rows.map(r=>[transportLabel(r),r.currents,r.n_test,ms(r.shared_training_s),ms(r.validation_search_s),
                ms(r.initialization_s_per_material),ms(r.fit_s_per_material),ms(r.pipeline_s_per_material)]))+
        '<p>Shared training and validation are one-time costs for each checkpoint. Each correction arm includes its 375-update base fit. PINN timing includes CUDA graph setup on first use for a given observation shape. Concurrent GPU jobs also affect wall time.</p>';
}

function transportNoise() {
    const cohort=byId("cohort").value;
    const rows=transportPrimary("gaussian_noisy").filter(r=>r.subsets[cohort].noisy_minus_clean_D!=null);
    if(!rows.length)return "";
    return '<h3>290 × 151 inverse models and PINN refinement</h3><p>Both networks in each pair were trained on their matching observations. PINN pairs share the current count, method, initializer type and anchor setting.</p>'+
        revisionTable(["Method and start","Currents","Paired materials","Median Δ D (percentage points)","Median Δ t₊ RMSE"],rows.map(r=>{
            const s=r.subsets[cohort];return [transportLabel(r),r.currents,s.n,num(s.noisy_minus_clean_D,3),num(s.noisy_minus_clean_t,5)];
        }));
}

function transportPoints(points,idx) {
    const cohort=byId("cohort").value;
    for(const r of transportPrimary()) {
        const s=r.subsets[cohort];
        points.push({r:{name:transportLabel(r)+" · 290 × 151",family:transportFamily(r),count:r.currents,per_s:r.pipeline_s_per_material,meta:{}},err:idx===1?s.D:s.t,n:s.n});
    }
}

function transportAccuracy() {
    const cohort = byId("cohort").value;
    const rows=transportPrimary();
    if (!rows.length) return "";
    const cells = rows.map(row => {
        const score = row.subsets[cohort];
        return [row.label, transportStart(row), row.experiment === "PINN" ? row.anchor : "—",
            row.currents, score.n, num(score.D,3), num(score.t,5), ms(row.pipeline_s_per_material)];
    });
    return '<h3>290 × 151 test-time training, derivative inputs and PINN refinement</h3>'+
        revisionTable(["Method","Initialization","Anchor α","Currents","Materials","D error (%)","t₊ RMSE","Time/material"],cells)+
        '<p><a href="#transport-290">View paired changes, budgets and training costs</a></p>';
}

let transportSeed=0, transportCohort="300", transportCount="", transportInit="";

function transportSelect(id,label,value,options) {
    return '<label>'+esc(label)+' <select id="'+id+'">'+options.map(([key,text])=>
        '<option value="'+esc(key)+'"'+(key===value?' selected':'')+'>'+esc(text)+'</option>').join("")+'</select></label>';
}

function transportStudy(onlyPinn=false) {
    const rows = transportRows();
    const show = experiment => rows.filter(row => row.experiment === experiment);
    let h=title(onlyPinn ? "300-material PINN refinement on the 290 × 151 grid" : "290-grid PINN and inverse models");
    if (!rows.length) return h+'<p>Completed results for this observation domain will appear here.</p>';
    h+='<p>D is scored by relative L₂ error in percent and t₊ by dimensionless RMSE. Each material uses the concentration range observed at its selected one or three currents. Both errors are medians across materials. Times are measured wall times on the RTX 4090. Several training jobs shared the GPU.</p>';
    h+='<p>The completed '+(dom()==="clean"?"clean":"corrected Gaussian")+' results cover '+show("TTT").length+
        ' TTT conditions, '+show("Derivative inputs").length+' derivative-input checkpoints and '+show("PINN").length+
        ' PINN conditions. Each PINN condition includes all 300 materials.</p>';
    if (!onlyPinn) {
        const selectRows=[["300","First 300 test materials"],["all","All 389 supervised test materials"]];
        const seeds=[...new Set(rows.filter(r=>r.experiment!=="PINN").map(r=>r.seed))].sort();
        if(!seeds.includes(transportSeed))transportSeed=0;
        h+='<div class="controls">'+transportSelect("transportSubset","Inverse-model evaluation cohort",transportCohort,selectRows)+
            (seeds.length>1?transportSelect("transportSeed","Inverse-model training seed",String(transportSeed),seeds.map(s=>[String(s),String(s)])):"")+
            '</div><transport-inverse-figure></transport-inverse-figure>';
        const tt=show("TTT");
        if(tt.length) {
            h+='<h3>Does test-time training improve property recovery?</h3>'+
                '<p>Each material receives its own copy of the matching seed-0 network and 150 AdamW updates on the conservation residual. The learning rate is chosen on validation materials. Each row compares that network before and after adaptation on the same observed interval.</p>'+
                revisionTable(["Model","Currents","Materials","Chosen LR","D before (%)","D after (%)","D improved","t₊ before","t₊ after","t₊ improved","TTT time/material"],
                    tt.map(r=>{const s=r.subsets[transportCohort];return [r.label,r.currents,s.n,r.selected_lr,num(s.baseline_D,3),num(s.D,3),s.D_improved+"/"+s.n,num(s.baseline_t,5),num(s.t,5),s.t_improved+"/"+s.n,ms(r.fit_s_per_material)];}));
            h+='<details><summary>Conservation residual and learning-rate selection</summary>'+
                revisionTable(["Model","Currents","Median residual before","Median residual after","Residual improved","Rate search","Shared pretraining"],tt.map(r=>
                    [r.label,r.currents,num(r.residual_before,5),num(r.residual_after,5),r.residual_improved+"/"+r.n_test,ms(r.validation_search_s),ms(r.shared_training_s)]))+
                '<p>The score is the median observed-range log-D MSE on 100 validation materials. The original schedule selects the best of the three positive rates. Zero steps provides a frozen-checkpoint comparison.</p>'+
                revisionTable(["Model","Currents","Zero steps","LR 0.00001","LR 0.0001","LR 0.001"],tt.map(r=>
                    [r.label,r.currents,r.validation_unadapted==null?"—":num(r.validation_unadapted,5),...["1e-05","0.0001","0.001"].map(lr=>num(r.validation_scores[lr],5))]))+'</details>';
        }
        const derivatives=show("Derivative inputs");
        if(derivatives.length) {
            h+='<h3>Observation derivatives as inverse-model inputs</h3>'+
                '<p>The added channels are ∂c/∂τ, ∂c/∂x, ∂²c/∂x² and ∂v/∂x, computed from the observed concentration and its reconstructed velocity. Each channel uses training-only normalization. The baseline uses the same seed, architecture family, training split and 100-epoch budget. This tests derivative conditioning as described in Goel et al., <i>PDEInvBench</i>, section 5.2.</p>'+
                revisionTable(["Model","Currents","Materials","Baseline D (%)","Derivatives D (%)","Baseline t₊","Derivatives t₊","Parameters (base → new)","Training","Baseline inference/material¹","Derivative inference/material"],
                    derivatives.filter(r=>r.seed===transportSeed).map(r=>{const s=r.subsets[transportCohort];return [r.label,r.currents,s.n,num(s.baseline_D,3),num(s.D,3),num(s.baseline_t,5),num(s.t,5),r.baseline_parameters+" → "+r.parameters,ms(r.shared_training_s),r.baseline_inference_s_matched==null?"—":ms(r.baseline_inference_s_matched),ms(r.fit_s_per_material)];}))+
                '<p class="fineprint">¹ The baseline inference time is filled when both checkpoints have been timed together with the held-out inputs resident on the GPU. Training and input preparation are separate.</p>';
            const bySeed=[];
            for(const architecture of ["fno","conv_mlp"]) for(const count of [1,3]) {
                const group=derivatives.filter(r=>r.architecture===architecture&&r.currents===count);
                if(group.length!==3)continue;
                const scores=group.map(r=>r.subsets[transportCohort]);
                const m=field=>median(scores.map(s=>s[field]));
                bySeed.push([architecture==="fno"?"FNO":"CNN-MLP",count,num(m("baseline_D"),3),num(m("D"),3),
                    scores.filter(s=>s.D<s.baseline_D).length+"/3",num(m("baseline_t"),5),num(m("t"),5),
                    scores.filter(s=>s.t<s.baseline_t).length+"/3"]);
            }
            if(bySeed.length)h+='<details><summary>Compare derivative inputs across all three training seeds</summary>'+
                '<p>Each entry is the median of three seed-level medians on the selected cohort. The improvement count compares each augmented model to its own seed-matched baseline.</p>'+
                revisionTable(["Model","Currents","Baseline D (%)","Derivatives D (%)","Seeds with lower D error","Baseline t₊","Derivatives t₊","Seeds with lower t₊ error"],bySeed)+'</details>';
        }
    }
    const pinn=show("PINN");
    if(pinn.length) {
        const starts=[["","All starts"],...Object.entries({center:"Center", fno:"FNO", fno_ttt:"FNO + TTT", fno_derivatives:"Derivative-input FNO"}).filter(([s])=>pinn.some(r=>r.start===s))];
        if(!starts.some(([s])=>s===transportInit))transportInit="";
        const visible=pinn.filter(r=>(!transportCount||String(r.currents)===transportCount)&&(!transportInit||r.start===transportInit));
        h+='<h3>500-update PINN refinement</h3><p>Each current and start uses the same 300 materials. Standard training uses 500 joint Adam updates. The three correction weights share 236 field-prefit and 139 joint updates, followed by 125 correction updates. During correction, w scales the sum of the normalized concentration and reconstructed-velocity observation losses. Each c or v network has 4,546 parameters. A TTT warm start adds its earlier 150 updates to the pipeline cost.</p>'+
            '<p>With α = 1, each run is anchored to its own frozen starting curves. Center uses the curves defined by eight coefficients at 0.5. FNO uses the plain prediction, and FNO + TTT uses the adapted prediction. The penalty is the mean of the relative L₂ changes in D(c) and t₊(c) over 301 concentrations on the observed interval, adapting equations 5–6 of Goel et al., <i>PDEInvBench</i>. Alpha zero uses the original objective. The clean, unanchored center rows reuse the verified 500-update clean controls.</p>'+
            '<transport-pinn-figure></transport-pinn-figure>'+
            '<div class="controls">'+transportSelect("transportCount","Currents",transportCount,[["","One and three"],["1","One"],["3","Three"]])+
            transportSelect("transportInit","PINN start",transportInit,starts)+'</div>'+
            revisionTable(["Method","Currents","Start","α","Anchor reference","Initial D (%)","Final D (%)","Initial t₊","Final t₊","PINN time/material","Pipeline time/material"],
                visible.map(r=>{const s=r.subsets.all;return [r.label,r.currents,transportStart(r),r.anchor,r.anchor_reference||"—",num(s.baseline_D,3),num(s.D,3),num(s.baseline_t,5),num(s.t,5),ms(r.fit_s_per_material),ms(r.pipeline_s_per_material)];}));
        const anchors=visible.filter(r=>r.anchor&&r.unanchored_D_change!=null);
        if(anchors.length) h+='<h4>Effect of anchoring with matched starts</h4><p>Negative median paired changes indicate smaller error with the anchor. Each change uses all 300 paired materials.</p>'+
            revisionTable(["PINN method","Currents","Start","Change in D (percentage points)","Change in t₊ RMSE"],
                anchors.map(r=>[r.label,r.currents,transportStart(r),num(r.unanchored_D_change,4),num(r.unanchored_t_change,6)]));
        if(visible.length)h+='<details><summary>Curve changes and agreement with observed fields</summary>'+
            '<p>Curve change is the median relative L₂ distance from the frozen reference, in percent. For an unanchored fit the reference is its start. Field RMSE uses the input concentration and velocity reconstructed from it. Property accuracy above uses the true synthetic properties.</p>'+
            revisionTable(["Method","Currents","Start","Anchor α","D curve change (%)","t₊ curve change (%)","c RMSE","v RMSE"],
            visible.map(r=>[r.label,r.currents,transportStart(r),r.anchor,num(r.D_drift_pct,3),num(r.t_drift_pct,3),num(r.median_c_rmse,6),num(r.median_v_rmse,6)]))+'</details>';
        const paired=visible.filter(r=>r.start!=="center"&&r.center_D_change!=null);
        if(paired.length)h+='<details><summary>Compare each learned start with center on the same 300 materials</summary><p>Each entry is the median of the material-level difference, learned start minus center, at the same anchor setting. Negative values favor the learned start.</p>'+
            revisionTable(["PINN method","Currents","Learned start","Anchor α","Change in D (percentage points)","Change in t₊ RMSE"],
            paired.map(r=>[r.label,r.currents,transportStart(r),r.anchor,num(r.center_D_change,4),num(r.center_t_change,6)]))+'</details>';
        const variants=visible.filter(r=>["fno_derivatives","fno_ttt"].includes(r.start)&&r.standard_FNO_start_D_change!=null);
        if(variants.length)h+='<details><summary>Compare derivative-input and TTT warm starts with the plain FNO</summary>'+
            '<p>Each difference is measured after the same 500 PINN updates, paired by material, current count, method and anchor setting. A negative value favors the listed start.</p>'+
            revisionTable(["PINN method","Currents","Warm start","Anchor α","Change in D (percentage points)","Change in t₊ RMSE"],
            variants.map(r=>[r.label,r.currents,transportStart(r),r.anchor,num(r.standard_FNO_start_D_change,4),num(r.standard_FNO_start_t_change,6)]))+'</details>';
    }
    const currentPairs=rows.filter(r=>r.seed===0 && r.three_minus_one_D!=null && (!onlyPinn || r.experiment==="PINN"));
    if(currentPairs.length) h+='<details><summary>Compare three currents with one current on the same materials</summary>'+
        '<p>The one-current measurement is included in the three-current set. Each prediction is scored over its own observed concentration interval. A wider interval can make property recovery harder. Each change below is the median of the paired material differences, three currents minus one.</p>'+
        revisionTable(["Method and start","Materials","Change in observed c span","Change in D (percentage points)","Change in t₊ RMSE"],currentPairs.map(r=>
            [transportLabel(r),r.n_test,num(r.three_minus_one_observed_span,4),num(r.three_minus_one_D,4),num(r.three_minus_one_t,6)]))+'</details>';
    return h+'<button class="export" onclick="revisionDownload(DB.transport290.summary_csv,\'transport290_accuracy_cost.csv\')">Download run summaries</button> '+
        '<button class="export" onclick="transportMaterials()">Download per-material scores</button>';
}

async function transportMaterials() {
    const packed=Uint8Array.from(atob(DB.transport290.materials_gz),c=>c.charCodeAt(0));
    const raw=new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"));
    revisionDownload(await new Response(raw).text(),"transport290_materials.csv");
}
