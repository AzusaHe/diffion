// The same material IDs are used throughout; a current with only t=0 cannot
// support a time-dependent PINN fit on its own.
function binnedRows(){
    return DB.equal_budget.rows.filter(r=>r.domain==="gaussian_noisy"&&r.dataset_revision===DB.corrected_noisy.revision);
}

function binnedCohort(row){
    if(!row)return [];
    const key=byId("cohort").value;
    if(key==="all")return row.observations;
    if(+key>8)return [];
    const ids=key==="6"?DB.equal_budget.shared_ids:DB.materials.slice(0,+key).map(m=>m.id);
    return row.observations.filter(o=>ids.includes(o[0]));
}

const binnedGrid=r=>r.observation_grid.replace("x"," × ");
const binnedArm=r=>r.arm==="slopes"?"With derivative loss":"Control";
const binnedKey=r=>r.slug+"__"+r.arm;

function binnedAccuracy(){
    if(byId("family").value&&byId("family").value!==groupNames[2])return "";
    const all=binnedRows();
    if(!all.length)return "";
    const heading='<h3>Downsampled PINNs · 1,000 updates per material</h3>';
    const available=all.filter(r=>binnedCohort(r).length);
    if(!available.length)return heading+'<p>These PINNs used the first eight held-out materials. Choose the eight-material cohort or all tested materials to see their scores.</p>';
    const groups=new Map();
    for(const r of available){
        const key=binnedKey(r);
        if(!groups.has(key))groups.set(key,new Map());
        groups.get(key).set(r.count,r);
    }
    const table=[...groups.values()].map(pair=>{
        const r=pair.values().next().value;
        const values=n=>{
            const fit=pair.get(n),obs=binnedCohort(fit);
            if(!obs.length)return ["—","—","—","—","—"];
            const [d,t,span]=metrics(obs);
            return [obs.length,num(d,3),num(t,5),num(span,4),ms(fit.per_s)];
        };
        return [r.name,binnedGrid(r),binnedArm(r),...values(1),...values(3)];
    });
    const costs=[];
    for(const r of all.filter(r=>r.arm==="control")){
        const schedules=new Map();
        for(const [i,stages] of r.stages_by_material.entries()){
            const key=JSON.stringify(stages);
            if(!schedules.has(key))schedules.set(key,{stages,ids:[]});
            schedules.get(key).ids.push(r.observations[i][0]);
        }
        for(const {stages,ids} of schedules.values())costs.push([r.name,binnedGrid(r),r.count,ids.join(", "),
            ...["ttt","field_prefit","physics_warmup","joint","material_only","correction"].map(k=>stages[k]||0),r.budget]);
    }
    const options=[...groups.entries()].map(([key,pair])=>{
        const r=pair.values().next().value;
        return '<option value="'+esc(key)+'">'+esc(r.name+" · "+binnedGrid(r)+" · "+binnedArm(r))+'</option>';
    }).join("");
    return heading+'<p>The 20 × 13 fit has six eligible materials with one current and eight with three. Materials 37 and 45 have only the initial frame at their first current. The fine variant uses the uploaded 40 × 26 grid and fits all eight at both current counts. Its clean counterpart used 40 × 104. Each row uses its own observed concentration interval. FNO + TTT starts come from the corrected 20 × 13 network.</p>'+
        revisionTable(["PINN and start","Input grid","Observed slope loss","One · materials","One · D (%)","One · t₊ RMSE","One · c span","One · time/material","Three · materials","Three · D (%)","Three · t₊ RMSE","Three · c span","Three · time/material"],table)+
        '<details><summary>Update counts by material and training stage</summary><p>Each stage allocation applies to both the control and its derivative-loss fit when available. At 40 × 26, materials 37 and 45 use a frozen FNO start for one current and spend all 1,000 updates on the PINN. The other six use 150 TTT and 850 PINN updates.</p>'+
        revisionTable(["PINN and start","Grid","Currents","Material IDs","FNO TTT","Field prefit","Physics warmup","Joint","Material only","Correction","Total"],costs)+'</details>'+
        '<details><summary>Inspect each material and its observed range</summary><label>Method and loss <select id="binnedCaseMethod">'+options+'</select></label><div id="binnedCases"></div></details>'+
        '<button class="export" onclick="revisionDownload(DB.corrected_binned_pinn.material_csv,\'corrected_binned_pinn_materials.csv\')">Download corrected equal-budget fits by material (CSV)</button>';
}

function showBinnedCases(){
    const selector=byId("binnedCaseMethod");
    if(!selector)return;
    const rows=binnedRows().filter(r=>binnedKey(r)===selector.value);
    const entries=rows.flatMap(r=>binnedCohort(r).map(o=>{
        const allocation=r.stages_by_material[r.observations.findIndex(a=>a[0]===o[0])];
        return [String(o[0]).padStart(6,"0"),r.count,binnedGrid(r),num(Math.max(0,o[3]),5),num(Math.min(2,o[4]),5),
                num(o[1],3),num(o[2],5),allocation.ttt||0,1000-(allocation.ttt||0)];
    }));
    byId("binnedCases").innerHTML=revisionTable(["Material","Currents","Grid","Scored c min","Scored c max","D (%)","t₊ RMSE","TTT updates","PINN updates"],entries);
}

function binnedCost(){
    if(byId("family").value&&byId("family").value!==groupNames[2])return "";
    const pilots=Object.values(runs).filter(r=>r.domain==="gaussian_noisy"&&r.family===groupNames[2]&&r.slug.startsWith("pinn_"));
    function section(heading,rows){
        return rows.length?'<h3>'+heading+'</h3>'+revisionTable(["Method","Loss","Grid","Currents","Materials","Shared training","TTT rate search","Start/material","PINN/material","Total/material"],
            rows.map(r=>[r.name,r.arm?binnedArm(r):"Control",binnedGrid(r),r.count,r.n,sec(r.training),sec(r.tuning),sec(r.init_s),ms(r.stage_s),ms(r.per_s)])):"";
    }
    return section("Downsampled PINNs · 1,000 updates",binnedRows())+
        section("Downsampled PINNs · original training schedules",pilots)+
        (pilots.length?'<button class="export" onclick="revisionDownload(DB.corrected_binned_pinn.pilot_csv,\'corrected_binned_pilot_accuracy_cost.csv\')">Download original-schedule pilot accuracy and cost (CSV)</button>':"")+
        pilot290Comparison("cost");
}

function binnedNoise(){
    if(byId("family").value&&byId("family").value!==groupNames[2])return "";
    const all=binnedRows();
    const clean=DB.equal_budget.rows.filter(r=>r.domain==="clean");
    const rows=[];
    for(const r of all){
        const ref=clean.find(c=>binnedKey(c)===binnedKey(r)&&c.count===r.count);
        const obs=binnedCohort(r);
        if(!ref||!obs.length)continue;
        const byId=new Map(ref.observations.map(o=>[o[0],o]));
        const d=obs.map(o=>o[1]-byId.get(o[0])[1]),t=obs.map(o=>o[2]-byId.get(o[0])[2]);
        rows.push([r.name,binnedArm(r),binnedGrid(r),r.count,obs.length,num(median(d),3),num(median(t),5)]);
    }
    let result=rows.length?'<h3>Downsampled PINNs · 1,000 updates</h3><p>Each difference pairs the same material, current selection, method and loss. For the fine variant the clean input used 40 × 104 and the corrected input uses 40 × 26.</p>'+
        revisionTable(["Method","Loss","Corrected grid","Currents","Matched materials","Median Δ D (pp)","Median Δ t₊ RMSE"],rows):"";
    const original=[];
    for(const r of Object.values(runs).filter(r=>r.domain==="gaussian_noisy"&&r.slug.startsWith("pinn_"))){
        const ref=runs["clean__"+r.count+"__"+r.slug],obs=binnedCohort(r);
        if(!ref||!obs.length)continue;
        const byId=new Map(ref.observations.map(o=>[o[0],o]));
        original.push([r.name,binnedGrid(r),r.count,obs.length,...[1,2].map((i,j)=>num(median(obs.map(o=>o[i]-byId.get(o[0])[i])),j?5:3))]);
    }
    if(original.length)result+='<h3>Downsampled PINNs · original schedules</h3>'+
        revisionTable(["Method","Corrected grid","Currents","Matched materials","Median Δ D (pp)","Median Δ t₊ RMSE"],original);
    return result+pilot290Comparison("noise");
}

function pilot290Comparison(view){
    const rows=[];
    for(const [key,label,prefix,step] of [["fine_cv","2,273 weights/field","","400"],
            ["fine_cv_width","4,546 weights/field","wide_","400"],["fine_cv_budget","4,546 weights/field","run500_","500"]]){
        const db=DB[key];
        for(const r of (db?.rows||[]).filter(r=>r.domain==="gaussian_noisy")){
            const fixed=db.cases[cvKey(r)];
            const row=[label,step,cvMethod[r.method],cvStart[r.start],r.currents];
            if(view==="cost"){
                const avg=k=>fixed.reduce((sum,c)=>sum+c[prefix+k],0)/fixed.length;
                rows.push([...row,r.n_test,ms(avg("archived_start_mean_s")),ms(avg("PINN_s")),ms(avg("pipeline_s"))]);
            }else{
                const clean=db.cases[cvKey({...r,domain:"clean"})];
                if(!clean)continue;
                const ids=new Set(binnedCohort({observations:fixed.map(c=>[c.material_id])}).map(c=>c[0]));
                const pairs=fixed.filter(c=>ids.has(c.material_id)).map(c=>[c,clean.find(s=>s.material_id===c.material_id)]);
                if(!pairs.length)continue;
                const diff=prop=>median(pairs.map(([c,s])=>c[prefix+prop+"_"+step]-s[prefix+prop+"_"+step]));
                rows.push([...row,pairs.length,num(diff("D_pct"),3),num(diff("t_rmse"),5)]);
            }
        }
    }
    if(!rows.length)return "";
    const extra=view==="cost"?["Materials","Start/material","PINN/material","Total/material"]:["Matched materials","Median Δ D (pp)","Median Δ t₊ RMSE"];
    return '<h3>290 × 151 PINN pilots · eight materials</h3>'+revisionTable(["Field network","PINN updates","Method","Coefficient start","Currents",...extra],rows);
}

function binnedTradePoints(points,idx){
    if(byId("family").value&&byId("family").value!==groupNames[2])return;
    for(const r of binnedRows()){
        const obs=binnedCohort(r);
        if(!obs.length)continue;
        points.push({r:{name:r.name+" · "+binnedGrid(r)+" · "+binnedArm(r)+" · 1,000 updates",count:r.count,
                        family:r.family,per_s:r.per_s,meta:{}}, err:median(obs.map(o=>o[idx])), n:obs.length});
    }
}
