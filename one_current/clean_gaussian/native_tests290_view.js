let crossSeed=0, crossSize=300;
const crossDomains={clean:"Clean",gaussian_noisy:"Corrected Gaussian"};
const crossModels={fno:"FNO",conv_mlp:"CNN-MLP"};

function nativeStudyDownloads(key,filename){
    return '<p><button class="export" onclick="revisionDownload(DB.'+key+'.summary_csv,\''+filename+'_summary.csv\')">Download all summaries (CSV)</button> '+
        '<button class="export" onclick="nativeStudyMaterials(\''+key+'\',\''+filename+'\')">Download per-material results (CSV)</button></p>';
}

async function nativeStudyMaterials(key,filename){
    const bytes=Uint8Array.from(atob(DB[key].materials_gz),c=>c.charCodeAt(0));
    const data=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    revisionDownload(await new Response(data).text(),filename+"_materials.csv");
}

function transferComparison290(size,seed){
    const rows=DB.cross290.rows.filter(r=>r.seed===seed&&r.n_test===size&&r.train_domain!==r.test_domain);
    const scores=[], pairs=[];
    for(const [architecture,model] of Object.entries(crossModels)){
        for(const train of Object.keys(crossDomains)){
            const pick=k=>rows.find(r=>r.architecture===architecture&&r.train_domain===train&&r.currents===k);
            const one=pick(1), three=pick(3);
            scores.push([model,crossDomains[train]+" → "+crossDomains[one.test_domain],
                num(one.D_median_pct,2),num(one.t_median_rmse,5),num(three.D_median_pct,2),num(three.t_median_rmse,5)]);
            if(architecture==="fno"){
                for(const fno of [one,three]){
                    const mlp=rows.find(r=>r.architecture==="conv_mlp"&&r.train_domain===train&&r.currents===fno.currents);
                    pairs.push(fno.D_median_pct<mlp.D_median_pct&&fno.t_median_rmse<mlp.t_median_rmse);
                }
            }
        }
    }
    const wins=pairs.filter(Boolean).length;
    return '<p>'+size+' held-out materials · training seed '+seed+' · 290 × 151 grid. Each entry is a median over materials, scored on the concentration range observed in the test data.</p>'+
        revisionTable(["Model","Training → testing","1 current · D error (%)","1 current · t₊ RMSE","3 currents · D error (%)","3 currents · t₊ RMSE"],scores)+
        '<p>For this seed, the FNO had lower median errors for both properties in '+(wins===4?'all four':wins+' of four')+' comparisons across transfer directions and current counts.</p>';
}

function crossDomain290(){
    let h=title("Clean ↔ corrected-noise transfer");
    if(!DB.cross290?.rows.length)return h+'<p>This copy has no completed transfer results.</p>';
    const rows=DB.cross290.rows.filter(r=>r.seed===crossSeed&&r.n_test===crossSize);
    h+='<p>Both models use frozen weights. Clean → corrected Gaussian means the model was trained on clean data and tested on corrected noisy profiles. The reverse direction uses a model trained on corrected noise.</p>'+
        '<div class="controls">'+transportSelect("crossSize","Held-out materials",String(crossSize),[["300","First 300 · solver cohort"],["389","All 389"]])+
        transportSelect("crossSeed","Training seed",String(crossSeed),[["0","0"],["1","1"],["2","2"]])+'</div>';
    h+='<h3>FNO and CNN-MLP transfer results</h3>'+transferComparison290(crossSize,crossSeed)+
        '<details><summary>Compare each transfer with its same-domain control</summary>';
    for(const target of Object.keys(crossDomains)){
        const other=target==="clean"?"gaussian_noisy":"clean", table=[];
        for(const [model,name] of Object.entries(crossModels)){
            for(const k of [1,3]){
                const matched=train=>rows.find(r=>r.architecture===model&&r.currents===k&&r.train_domain===train&&r.test_domain===target);
                const own=matched(target), transfer=matched(other);
                if(!own||!transfer)continue;
                table.push([name,k,num(own.D_median_pct,3),num(transfer.D_median_pct,3),num(transfer.D_median_pct-own.D_median_pct,3),
                    num(own.t_median_rmse,5),num(transfer.t_median_rmse,5),num(transfer.t_median_rmse-own.t_median_rmse,5)]);
            }
        }
        h+='<h3>Test on '+(target==="clean"?"clean observations":"corrected Gaussian observations")+'</h3>'+
            revisionTable(["Model","Currents","D (%) · trained on "+crossDomains[target],"D (%) · trained on "+crossDomains[other],"Δ D (pp)",
                "t₊ RMSE · trained on "+crossDomains[target],"t₊ RMSE · trained on "+crossDomains[other],"Δ t₊ RMSE"],table);
    }
    const cohort=DB.cross290.rows.filter(r=>r.n_test===crossSize);
    const differences=cohort.filter(r=>r.train_domain!==r.test_domain).map(r=>{
        const control=cohort.find(c=>c.train_domain===r.test_domain&&c.test_domain===r.test_domain&&c.currents===r.currents&&c.seed===r.seed&&c.architecture===r.architecture);
        return [Math.abs(r.D_median_pct-control.D_median_pct),Math.abs(r.t_median_rmse-control.t_median_rmse)];
    });
    h+='<p class="report-caption">Δ is the cross-domain median error minus the same-domain median.</p></details>'+
        '<p class="summary">Across all three seeds on these '+crossSize+' materials, switching the training domain at fixed test inputs changed median D error by at most <b>'+num(Math.max(...differences.map(v=>v[0])),3)+' percentage points</b> and median t₊ RMSE by at most <b>'+num(Math.max(...differences.map(v=>v[1])),5)+'</b>.</p>'+
        '<details><summary>Checkpoint controls and inference cost</summary>'+
        '<p>Each model uses the normalization learned on its training domain. The corrected tests use the supplied 290 × 151 noise realization, valid times and masks. Each 389-material in-domain replay was checked against the archived coefficient predictions. Inference time is measured over ten synchronized passes on 389 materials and excludes feature preparation.</p>'+
        revisionTable(["Model","Currents","Trained on","Tested on","Original training","Feature prep / 389","Inference / material","Max in-domain |Δθ|"],
            rows.map(r=>[crossModels[r.architecture],r.currents,crossDomains[r.train_domain],crossDomains[r.test_domain],ms(r.train_s),
                ms(r.normalized_feature_prep_s_full389),ms(r.inference_s_per_material),r.train_domain===r.test_domain?num(r.max_abs_theta_diff_vs_archive,6):"—"]))+'</details>'+
        nativeStudyDownloads("cross290","cross_domain_290");
    return h;
}

function zirongResults(study){
    if(!study)return "";
    const primary=study.rows.filter(r=>["benchmark300","benchmark_subset"].includes(r.scope));
    const archive=study.rows.filter(r=>["archive344","archive389"].includes(r.scope));
    function table(rows,showWindow){
        const columns=["Observations","Start","Solver cells","Materials"];
        if(showWindow)columns.push("Scoring interval");
        columns.push("Median D error (%)","Median t₊ RMSE","Mean objective calls","Mean fit time (s)");
        return revisionTable(columns,rows.map(r=>{
            const cells=[crossDomains[r.domain],r.start,r.protocol==="multistart"?290:580,r.n];
            if(showWindow)cells.push(r.window);
            return [...cells,num(r.D_median_pct,4),num(r.t_median_rmse,6),num(r.evals_mean,1),num(r.seconds_mean,1)];
        }));
    }
    let h='<h3>One-current fits from Zirong-JAX</h3>'+
        '<p>Each material contributes one selected current. D is the relative L₂ error in percent. The dimensionless t₊ RMSE measures error in the transference number. Both properties are scored over the concentration interval observed for that material and current.</p>'+
        table(primary,false)+
        '<p>The two clean starts cover the same 255 materials. The other 45 had no clean input in this branch. Both noisy rows cover the benchmark’s 300 test materials. The multistart row selects those 300 IDs from 389 archived fits. Its solver mesh, time stepping and budget also differ from the FNO run. The branch has no three-current fits or noisy center-only fit.</p>';
    for(const protocol of study.protocols){
        h+='<h4>'+esc(protocol.title)+'</h4><p>'+esc(protocol.settings)+' '+esc(protocol.timing_note)+'</p>'+
            '<p>'+esc(protocol.noise_note)+' <a href="'+esc(protocol.source_url)+'">Solver files and fits</a></p>';
    }
    if(archive.length){
        h+='<details><summary>Original noisy multistart archive and scoring intervals</summary>'+
            '<p>The same fitted coefficients can be evaluated over either the clean or noisy observed interval when the corresponding bounds are available.</p>'+table(archive,true)+'</details>';
    }
    return h+'<p><a href="'+esc(study.source_url)+'">Source revision · Zirong-JAX '+esc(study.commit.slice(0,7))+'</a></p>';
}

function zirongCost(){
    const family=byId("family").value;
    if(family&&family!==groupNames[1])return "";
    const rows=(DB.zirong_jax290?.rows||[]).filter(r=>r.domain===dom()&&["benchmark300","benchmark_subset"].includes(r.scope));
    if(!rows.length)return "";
    return '<h3>Zirong-JAX · one-current differentiable solver</h3>'+
        revisionTable(["Start","Solver cells","Materials","Median calls","Mean calls","Mean CPU fit time (s)"],
            rows.map(r=>[r.start,r.protocol==="multistart"?290:580,r.n,num(r.median_evaluations,0),
                num(r.evals_mean,1),num(r.seconds_mean,1)]))+
        '<p>Reported times include JIT compilation and optimization. The three-start total covers all three fits. The single-start timer begins after initialization. <a href="#jax-290">View solver configurations and accuracy</a>.</p>';
}

function jaxSolver290(){
    let h=title("JAX differentiable solver");
    h+='<p>L-BFGS-B fits eight bounded transport coefficients to each material’s valid concentration observations. JAX differentiates the concentration loss through the finite-volume solver. The center start sets each coefficient to 0.5. The FNO start uses the 290 × 151 network trained on the matching observation domain.</p>';
    h+=zirongResults(DB.zirong_jax290);
    const study=DB.jax290, rows=study?.rows||[];
    h+='<h3>Local 500-iteration comparison · 300 held-out materials</h3>';
    h+='<p>The forward model advances 580 finite-volume cells, then averages adjacent simulated cells to match the 290 observed bins. It uses 16 Crank–Nicolson substeps per positive observation interval with a Rannacher start. Each current contributes its own valid frames. The corrected Gaussian measurements enter at their supplied resolution.</p>';
    if(rows.length){
        h+='<p>Each row shows medians over 300 fits. D is relative L₂ error (%) and t₊ is dimensionless RMSE, scored over the material’s observed concentration range. The two starts use the same materials, selected currents, observation grid and masks.</p>'+
            revisionTable(["Observations","Currents","Start","D before (%)","D after (%)","t₊ before","t₊ after","Final concentration RMSE"],
              rows.map(r=>[crossDomains[r.domain],r.currents,r.start==="fno"?"FNO":"Center",num(r.initial_D_median_pct,3),num(r.D_median_pct,3),
                  num(r.initial_t_median_rmse,5),num(r.t_median_rmse,5),num(r.median_c_rmse,7)]))+
            '<h3>Optimization cost</h3><p>One objective call computes a concentration loss and its gradient for the selected currents. A line search can evaluate several trial points per iteration. Worker times exclude compilation and FNO inference. The fit stops at convergence, the 500-iteration or 2,000-call limit, or the 600-second worker wall-time cap. The reported curves use the best valid evaluation.</p>'+
            revisionTable(["Observations","Currents","Start","Materials","Median function calls","Median fit time","Mean fit time","Optimizer converged","Reached wall cap","No valid evaluation"],
              rows.map(r=>[crossDomains[r.domain],r.currents,r.start==="fno"?"FNO":"Center",r.n_test,num(r.median_evaluations,1),
                  ms(r.median_fit_s),ms(r.mean_fit_s),r.converged,r.wall_capped,r.no_valid_evaluation]))+
            nativeStudyDownloads("jax290","jax_290");
    }
    if(rows.length<8){
        h+='<p class="summary">The local run has completed '+rows.length+' of 8 conditions. Each condition covers 300 materials for one observation domain, current count and start.</p>';
    }
    h+='<h3>Earlier JAX result from main</h3>'+
        '<p>The archived three-current study used 40 solver cells, 20 observed spatial bins and 13 positive observation times on its own synthetic dataset. Its clean targets were generated with the same solver and grid. That setup admits the near-exact fits below.</p>'+
        revisionTable(["Archived start","Materials","Median D error (%)","Median t₊ RMSE","Median calls","Median fit time"],
            [["Center",300,"1.06 × 10⁻⁷","5.25 × 10⁻¹⁰","82.5","3.43 s"],["FNO",300,"9.95 × 10⁻⁸","5.00 × 10⁻¹⁰","79","3.18 s"]])+
        '<p><a href="https://github.com/AzusaHe/diffion/tree/f913695/results/lbfgs">Original optimizer archives on main</a></p>';
    return h;
}
