// The reference configurations are the experiments run on the original Gaussian data.
// Match corrected records by current count, cohort, input grid and starting model.
function noiseRetestTables() {
    const domain="gaussian_noisy", revision=DB.corrected_noisy.revision;
    const correctedRun=(count,slug)=>{
        const r=DB.runs[domain+"__"+count+"__"+slug];
        return r?.meta.dataset_revision===revision?r:null;
    };
    const equal=DB.equal_budget.rows.filter(r=>r.domain===domain&&r.dataset_revision===revision);
    const fine=DB.fine_df.conditions.filter(r=>r.domain===domain&&r.dataset_revision===revision);
    const pinn=(DB.transport290?.rows||[]).filter(r=>r.domain===domain&&r.experiment==="PINN"&&
        r.dataset_revision===revision&&r.n_test===300&&r.anchor===0);
    const missing=[],changed=[];
    const yes="Retested", no="Not retested";
    function add(table,method,setup,forCount,note){
        const cells=[1,3].map(forCount);
        if(cells.some(s=>s!==yes))table.push([method,setup,...cells,note]);
    }
    function groupStatus(keys,check){
        const done=keys.filter(check).length;
        return done===keys.length?yes:done===0?no:done+" of "+keys.length+" retested";
    }
    function tttStatus(arch,count){
        const slug=arch+"_ttt", r=correctedRun(count,slug);
        const seeds=DB.seeds[domain+"__"+count+"__"+slug]||[];
        if(r?.n===389&&seeds.length===3)return yes;
        if(r?.n===389)return "389 materials · "+seeds.length+" of 3 seeds";
        if(arch==="fno"){
            const pilot=DB.fine_cv?.cases[domain+"__"+count+"__standard_fno_ttt"]||[];
            if(pilot.length){
                const n=pilot.filter(r=>r.archived_TTT_updates>0).length;
                return "Pilot only · "+n+" of "+pilot.length+" adapted";
            }
        }
        return no;
    }
    add(missing,"Dense MLP + TTT","20 × 13 · 389 materials · seeds 0, 1, 2",k=>tttStatus("mlp",k),
        "The 290 × 151 TTT result uses a CNN-MLP with a different input architecture.");
    add(changed,"FNO + TTT","20 × 13 · 389 materials · seeds 0, 1, 2",k=>tttStatus("fno",k),
        "The corrected pilot used seed 0 to initialize PINNs. At one current, materials 37 and 45 had only an initial frame and kept the frozen FNO prediction.");
    add(missing,"TTT conservation residual before and after adaptation","20 × 13 · FNO and dense MLP · 389 materials · seed 0",
        k=>groupStatus(["fno","mlp"],s=>DB.residuals?.[domain+"__"+k+"__"+s]?.n===389),
        "The 290 × 151 TTT tab reports a separate residual comparison on that grid.");
    add(missing,"Standalone native CNN","1,160 spatial cells · 48 keyframes · 389 materials",
        k=>correctedRun(k,"cnn")?.n===389?yes:no,
        "The supervised grid sweep includes a separate CNN-MLP.");
    add(missing,"Native CNN → staged PINN","Original 1-material diagnostic and 6-material, 1,000-update comparison",
        k=>groupStatus(["diagnostic","equal"],arm=>arm==="diagnostic"?Boolean(correctedRun(k,"cnn_pinn")):
            equal.some(r=>r.slug==="cnn_pinn"&&r.count===k&&r.n===6)),
        "Both historical schedules use the native CNN start.");
    const solvers=["nm","cmaes","bo"];
    const optimizerNames="Nelder–Mead, CMA-ES and Bayesian optimization";
    add(missing,"L-BFGS-B","20 × 13 · 300 materials",
        k=>groupStatus(["center","mlp","mlp_ttt","fno","fno_ttt"],s=>correctedRun(k,"lbfgs_"+s)?.n===300),
        "The five starts were center, MLP, MLP + TTT, FNO and FNO + TTT.");
    add(missing,optimizerNames,"20 × 13 · center and FNO + TTT starts",
        k=>groupStatus(solvers.flatMap(m=>["center","fno_ttt"].map(s=>m+"_"+s)),slug=>Boolean(correctedRun(k,slug))),
        "Nelder–Mead and CMA-ES used 300 materials. Bayesian optimization used 30.");
    add(missing,optimizerNames,"290 × 151 · 300 materials · 20 × 13 MLP, MLP + TTT and FNO + TTT starts",
        k=>groupStatus(solvers.flatMap(m=>["mlp","mlp_ttt","fno_ttt"].map(s=>[m,s])),
            ([m,s])=>fine.some(r=>r.currents===k&&r.optimizer===m&&r.start===s&&r.initialization_grid==="20x13")),
        "The corrected 290 × 151 solver comparison includes center and native 290 × 151 FNO starts.");
    add(changed,optimizerNames,"290 × 151 · 300 materials · plain FNO start",
        k=>fine.some(r=>r.currents===k&&r.start==="fno"&&r.initialization_grid==="290x151")&&
            !fine.some(r=>r.currents===k&&r.start==="fno"&&r.initialization_grid==="20x13")?"Initializer grid changed":
            groupStatus(solvers,m=>fine.some(r=>r.currents===k&&r.optimizer===m&&r.start==="fno"&&r.initialization_grid==="20x13")),
        "The historical FNO used 20 × 13 inputs. The corrected FNO uses 290 × 151 inputs. Center-start fits were retested on the corrected observations.");
    add(changed,"500-update PINN · FNO + TTT start","290 × 151 · 300 materials · standard and correction weights 1 and 100",
        k=>groupStatus(["standard","correction_w1","correction_w100"],m=>pinn.some(r=>r.currents===k&&r.method===m&&r.start==="fno_ttt"&&r.initialization_grid==="20x13"))===yes?yes:
            pinn.some(r=>r.currents===k&&r.start==="fno_ttt"&&r.initialization_grid==="290x151")?"Initializer grid changed":no,
        "The corrected 300-material fits use a 290 × 151 FNO + TTT start. The separate eight-material width and budget comparisons retain the 20 × 13 start.");
    add(changed,"Fine-grid data-first PINN","Historical 40 × 104 observations · center and FNO + TTT starts",
        k=>equal.some(r=>r.count===k&&r.slug.startsWith("pinn_fine_")&&r.observation_grid==="40x104")?yes:
            equal.some(r=>r.count===k&&r.slug.startsWith("pinn_fine_")&&r.observation_grid==="40x26")?"Observation grid changed":no,
        "The corrected reruns use the supplied 40 × 26 observations for the original schedules, equal-budget fits and derivative-loss comparisons.");
    const countNote=k=>{
        const r=equal.find(r=>r.count===k&&r.slug==="pinn_standard_cv_center"&&r.arm==="control");
        return r?(r.n===8?yes:r.n+" of 8 eligible"):no;
    };
    add(changed,"20 × 13 PINNs","Eight-material pilot · original schedules, equal budget and derivative-loss comparisons",countNote,
        "At one current the 20 × 13 records for materials 37 and 45 contain only the initial frame. Three-current fits and all 40 × 26 fits include both materials.");
    return {missing,changed};
}

function showNoiseRetests(){
    const {missing,changed}=noiseRetestTables();
    function section(heading,rows){
        if(!rows.length)return "";
        return "<h3>"+heading+"</h3>"+revisionTable(["Method or measurement","Historical configuration","1 current","3 currents","Corrected coverage"],rows);
    }
    return title("Noise retest status")+
        '<p>This compares experiments run on the original <code>data/gaussian_noisy</code> observations with runs on <code>data/Corrected_noisy_data</code>. Each column refers to the number of current densities per material. The <a href="#accuracy">Accuracy</a> table shows a noisy score only where corrected predictions are available.</p>'+
        section("Historical results without a corrected retest",missing)+section("Partial retests and changed configurations",changed);
}

function retestLink(){
    const guide=byId("noiseRetestGuide");
    if(!guide)return;
    guide.hidden=!["accuracy","fine-grid","noise","seeds","cost","trade","cases","ttt-290","transport-290"].includes(tab);
    if(guide.hidden)return;
    const note=tab==="fine-grid"?"The corrected solver runs cover the center and native 290 × 151 FNO starts.":
        tab==="ttt-290"||tab==="seeds"?"The 20 × 13 and 290 × 151 TTT experiments have different corrected coverage.":
        "Some historical Gaussian results have no corrected counterpart. Other reruns used a different grid or fewer materials.";
    guide.innerHTML='<a href="#noise-retests">Noise retest status</a><span>'+note+'</span>';
}
