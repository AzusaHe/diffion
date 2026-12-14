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
    const tables=[native290Accuracy()];
    for(const [experiment,heading,link] of [["TTT","Test-time training","ttt-290"],["Derivative inputs","Derivative-input models","inverse-derivatives"],["PINN","500-update PINN refinement","transport-290"]]){
        const pairs=new Map();
        for(const row of rows.filter(r=>r.experiment===experiment)){
            const key=JSON.stringify([row.method,row.start,row.anchor,row.reference_policy]);
            if(!pairs.has(key))pairs.set(key,new Map());
            pairs.get(key).set(row.currents,row);
        }
        if(!pairs.size)continue;
        const cells=[];
        for(const pair of pairs.values()){
            const first=pair.values().next().value;
            const start=transportStart(first);
            const values=count=>{
                const r=pair.get(count);
                if(!r)return ["—","—","—","—"];
                const s=r.subsets[cohort];
                return [s.n,num(s.D,3),num(s.t,5),ms(r.pipeline_s_per_material)];
            };
            cells.push([first.label,first.start==="center"?"Center":start?start+" · 290 × 151":"—",experiment==="PINN"?first.anchor:"—",...values(1),...values(3)]);
        }
        tables.push('<h3>'+heading+' · 290 × 151</h3>'+
            revisionTable(["Method","Starting network","Anchor α","One · materials","One · D (%)","One · t₊ RMSE","One · time/material","Three · materials","Three · D (%)","Three · t₊ RMSE","Three · time/material"],cells)+
            '<p><a href="#'+link+'">Open '+heading.toLowerCase()+' details</a></p>');
    }
    return tables.join("");
}

let transportSeed=0, transportCohort="300", transportCount="", transportMethod="standard", transportAlpha="0";
let transportQuestion="starts";

function transportSelect(id,label,value,options) {
    return '<label>'+esc(label)+' <select id="'+id+'">'+options.map(([key,text])=>
        '<option value="'+esc(key)+'"'+(key===value?' selected':'')+'>'+esc(text)+'</option>').join("")+'</select></label>';
}

function transportStudy(experiment="PINN") {
    const rows = transportRows().filter(r=>r.experiment===experiment);
    const show = experiment => rows.filter(row => row.experiment === experiment);
    const captions={"PINN":"PINN refinement","TTT":"Test-time training","Derivative inputs":"Derivative inputs"};
    let h=title(captions[experiment]);
    if(experiment==="PINN")h+='<p><a href="#pinn-workflows">See the PINN training workflows</a></p>';
    if (!rows.length) return h+'<p>Completed results for this observation domain will appear here.</p>';
    h+='<p class="analysis-meta">290 × 151 grid · '+(dom()==="clean"?"Clean":"Corrected Gaussian noise")+
        ' · '+(experiment==="PINN"?"300 materials":"389 held-out materials, including the 300-material PINN cohort")+'</p>';
    if (experiment!=="PINN") {
        const selectRows=[["300","First 300 test materials"],["all","All 389 supervised test materials"]];
        const seeds=[...new Set(rows.filter(r=>r.experiment!=="PINN").map(r=>r.seed))].sort();
        if(!seeds.includes(transportSeed))transportSeed=0;
        h+='<div class="controls">'+transportSelect("transportSubset","Inverse-model evaluation cohort",transportCohort,selectRows)+
            (seeds.length>1?transportSelect("transportSeed","Inverse-model training seed",String(transportSeed),seeds.map(s=>[String(s),String(s)])):"")+
            '</div><transport-inverse-figure experiment="'+experiment+'"></transport-inverse-figure>';
        const tt=show("TTT");
        if(tt.length) {
            h+='<p>TTT adapts a separate copy of the seed-0 network to each material with 150 AdamW updates on its conservation residual. The chart and table compare the same material before and after adaptation.</p><h3>Before and after adaptation</h3>'+
                revisionTable(["Model","Currents","Materials","Chosen LR","D before (%)","D after (%)","D improved","t₊ before","t₊ after","t₊ improved","TTT time/material"],
                    tt.map(r=>{const s=r.subsets[transportCohort];return [r.label,r.currents,s.n,r.selected_lr,num(s.baseline_D,3),num(s.D,3),s.D_improved+"/"+s.n,num(s.baseline_t,5),num(s.t,5),s.t_improved+"/"+s.n,ms(r.fit_s_per_material)];}));
            h+='<details><summary>Conservation residual and learning-rate selection</summary>'+
                revisionTable(["Model","Currents","Materials","Median residual before","Median residual after","Residual improved","Rate search","Shared pretraining"],tt.map(r=>{
                    const s=r.subsets[transportCohort];return [r.label,r.currents,s.n,num(s.residual_before,5),num(s.residual_after,5),s.residual_improved+"/"+s.n,ms(r.validation_search_s),ms(r.shared_training_s)];}))+
                '<p>The score is the median observed-range log-D MSE on 100 validation materials. The original schedule selects the best of the three positive rates. Zero steps provides a frozen-checkpoint comparison.</p>'+
                revisionTable(["Model","Currents","Zero steps","LR 0.00001","LR 0.0001","LR 0.001"],tt.map(r=>
                    [r.label,r.currents,r.validation_unadapted==null?"—":num(r.validation_unadapted,5),...["1e-05","0.0001","0.001"].map(lr=>num(r.validation_scores[lr],5))]))+'</details>';
        }
        const derivatives=show("Derivative inputs");
        if(derivatives.length) {
            const chosen=derivatives.filter(r=>r.seed===transportSeed);
            h+='<p>The augmented network receives four extra observations per current, ∂c/∂τ, ∂c/∂x, ∂²c/∂x² and ∂v/∂x. Both networks use the same seed and 100 training epochs. Velocity is reconstructed from concentration.</p><h3>Matched model comparisons</h3>'+
                revisionTable(["Network","Currents","Baseline D (%)","With derivatives D (%)","Baseline t₊","With derivatives t₊"],
                    chosen.map(r=>{const s=r.subsets[transportCohort];return [r.architecture==="fno"?"FNO":"CNN-MLP",r.currents,num(s.baseline_D,3),num(s.D,3),num(s.baseline_t,5),num(s.t,5)];}))+
                '<details><summary>Network sizes and measured cost</summary>'+
                revisionTable(["Network","Currents","Parameters (base → new)","Training","Baseline inference/material","Derivative inference/material"],
                    chosen.map(r=>[r.architecture==="fno"?"FNO":"CNN-MLP",r.currents,r.baseline_parameters+" → "+r.parameters,ms(r.shared_training_s),r.baseline_inference_s_matched==null?"—":ms(r.baseline_inference_s_matched),ms(r.fit_s_per_material)]))+
                '<p>Inference timings use matching held-out inputs resident on the GPU. The added channels follow section 5.2 of Goel et al., <i>PDEInvBench</i>.</p></details>';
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
        const methods=[["standard","Standard PINN"],["correction_w001","Correction · w = 0.01"],["correction_w1","Correction · w = 1"],["correction_w100","Correction · w = 100"]];
        const allowed=r=>!transportCount||String(r.currents)===transportCount;
        const visible=pinn.filter(r=>allowed(r)&&r.method===transportMethod&&(transportQuestion==="anchor"||String(r.anchor)===transportAlpha));
        const anchors=pinn.filter(r=>allowed(r)&&r.anchor===1&&r.method===transportMethod&&r.unanchored_D_change!=null);
        const choices=[["starts","Compare starting points"],["anchor","Measure the anchor effect"]];
        h+='<div class="controls">'+transportSelect("transportQuestion","Comparison",transportQuestion,choices)+
            transportSelect("transportMethod","PINN training",transportMethod,methods)+
            transportSelect("transportCount","Table currents",transportCount,[["","One and three"],["1","One"],["3","Three"]])+
            (transportQuestion==="starts"?transportSelect("transportAlpha","Curve anchor",transportAlpha,[["0","Off"],["1","On · α = 1"]]):"")+'</div>';
        if(transportQuestion==="starts"){
            h+='<transport-pinn-figure method="'+transportMethod+'" anchor="'+transportAlpha+'"></transport-pinn-figure>'+
                '<h3>How much did refinement change the prediction?</h3>'+
                revisionTable(["Currents","Start","D before (%)","D after (%)","t₊ before","t₊ after","Time/material"],
                    visible.map(r=>{const s=r.subsets.all;return [r.currents,transportStart(r),num(s.baseline_D,3),num(s.D,3),num(s.baseline_t,5),num(s.t,5),ms(r.pipeline_s_per_material)];}));
        }else{
            const without=r=>pinn.find(b=>b.anchor===0&&b.method===r.method&&b.start===r.start&&b.currents===r.currents);
            h+='<h3>What changed when the starting curves were anchored?</h3>'+
                '<p>Each comparison keeps the same 300 materials, starting point, current selection and training budget. The final two columns give the median of the material-level changes. Negative values favor anchoring.</p>'+
                revisionTable(["Currents","Start","D off (%)","D on (%)","t₊ off","t₊ on","Paired Δ D (pp)","Paired Δ t₊"],
                    anchors.map(r=>{const a=r.subsets.all,b=without(r).subsets.all;return [r.currents,transportStart(r),num(b.D,3),num(a.D,3),num(b.t,5),num(a.t,5),num(r.unanchored_D_change,4),num(r.unanchored_t_change,6)];}));
            if(!anchors.length)h+='<p>A matched anchor comparison for this selection is still in progress.</p>';
        }
        h+='<details><summary>Training schedule, starting points and anchor definition</summary>'+
            '<p>Standard PINN uses 500 joint Adam updates. Data-first + correction uses 236 concentration/velocity prefit updates, 139 joint updates, then 125 correction updates. During correction, w scales the two observation losses. Each field network has 4,546 parameters. A TTT start adds 150 earlier adaptation updates.</p>'+
            '<p>Center sets eight normalized coefficients to 0.5. FNO, FNO + TTT and derivative-input FNO use separate predictions from the matching 290-grid models. With α = 1, each run uses its own starting curves as the fixed reference. The anchor averages relative L₂ changes in D and t₊ over the observed range. The unanchored clean center arms reuse the 500-update clean controls.</p></details>'+
            '<details><summary>Inspect individual conditions, field errors and costs</summary>'+
            revisionTable(["Method","Currents","Start","α","D before (%)","D after (%)","t₊ before","t₊ after","PINN time/material","Pipeline time/material"],
                pinn.filter(allowed).map(r=>{const s=r.subsets.all;return [r.label,r.currents,transportStart(r),r.anchor,num(s.baseline_D,3),num(s.D,3),num(s.baseline_t,5),num(s.t,5),ms(r.fit_s_per_material),ms(r.pipeline_s_per_material)];}));
        if(visible.length)h+='<h4>Curve changes and agreement with observed fields</h4>'+
            '<p>Curve change is the median relative L₂ distance from the frozen reference, in percent. For an unanchored fit the reference is its start. Field RMSE uses the input concentration and velocity reconstructed from it. Property accuracy above uses the true synthetic properties.</p>'+
            revisionTable(["Method","Currents","Start","Anchor α","D curve change (%)","t₊ curve change (%)","c RMSE","v RMSE"],
            visible.map(r=>[r.label,r.currents,transportStart(r),r.anchor,num(r.D_drift_pct,3),num(r.t_drift_pct,3),num(r.median_c_rmse,6),num(r.median_v_rmse,6)]));
        const paired=visible.filter(r=>r.start!=="center"&&r.center_D_change!=null);
        if(paired.length)h+='<details><summary>Compare each learned start with center on the same 300 materials</summary><p>Each entry is the median of the material-level difference, learned start minus center, at the same anchor setting. Negative values favor the learned start.</p>'+
            revisionTable(["PINN method","Currents","Learned start","Anchor α","Change in D (percentage points)","Change in t₊ RMSE"],
            paired.map(r=>[r.label,r.currents,transportStart(r),r.anchor,num(r.center_D_change,4),num(r.center_t_change,6)]))+'</details>';
        const variants=visible.filter(r=>["fno_derivatives","fno_ttt"].includes(r.start)&&r.standard_FNO_start_D_change!=null);
        if(variants.length)h+='<details><summary>Compare derivative-input and TTT warm starts with the plain FNO</summary>'+
            '<p>Each difference is measured after the same 500 PINN updates, paired by material, current count, method and anchor setting. A negative value favors the listed start.</p>'+
            revisionTable(["PINN method","Currents","Warm start","Anchor α","Change in D (percentage points)","Change in t₊ RMSE"],
            variants.map(r=>[r.label,r.currents,transportStart(r),r.anchor,num(r.standard_FNO_start_D_change,4),num(r.standard_FNO_start_t_change,6)]))+'</details>';
        h+='</details>';
    }
    const cohort=experiment==="PINN"?"300":transportCohort;
    const currentPairs=rows.filter(r=>r.seed===(experiment==="PINN"?0:transportSeed) && r.subsets[cohort].three_minus_one_D!=null &&
        (experiment!=="PINN"||r.method===transportMethod&&(transportQuestion==="anchor"||String(r.anchor)===transportAlpha)));
    if(currentPairs.length) h+='<details><summary>Compare three currents with one current on the same materials</summary>'+
        '<p>The one-current measurement is included in the three-current set. Each prediction is scored over its own observed concentration interval. A wider interval can make property recovery harder. Each change below is the median of the paired material differences, three currents minus one.</p>'+
        revisionTable(["Method and start","Materials","Change in observed c span","Change in D (percentage points)","Change in t₊ RMSE"],currentPairs.map(r=>{
            const s=r.subsets[cohort];return [transportLabel(r),s.n,num(s.three_minus_one_observed_span,4),num(s.three_minus_one_D,4),num(s.three_minus_one_t,6)];}))+'</details>';
    return h+'<div class="report-section-links"><button class="export" onclick="revisionDownload(DB.transport290.summary_csv,\'transport290_accuracy_cost.csv\')">Download run summaries</button> '+
        '<button class="export" onclick="transportMaterials()">Download per-material scores</button></div>';
}

async function transportMaterials() {
    const packed=Uint8Array.from(atob(DB.transport290.materials_gz),c=>c.charCodeAt(0));
    const raw=new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"));
    revisionDownload(await new Response(raw).text(),"transport290_materials.csv");
}
