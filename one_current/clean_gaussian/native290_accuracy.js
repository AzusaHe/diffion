function native290Accuracy() {
    const family=byId("family").value, cohort=byId("cohort").value;
    const tables=[];
    function show(label, link, records, method, cost) {
        const rows=records.filter(r=>r.subsets?.[cohort]).map(r=>{
            const s=r.subsets[cohort];
            return [method(r),r.currents,s.n,num(s.D,3),num(s.t,5),num(s.observed_span,4),ms(cost(r))];
        });
        if(rows.length)tables.push('<h3>'+label+' · 290 × 151</h3>'+
            revisionTable(["Method","Currents","Materials","Median D (%)","Median t₊ RMSE","Median c span","Mean time/material"],rows)+
            '<p><a href="#'+link+'">Open '+label.toLowerCase()+' details</a></p>');
    }
    if(!family||family===groupNames[0]){
        const rows=(DB.cross290?.rows||[]).filter(r=>r.seed===0&&r.train_domain!==r.test_domain&&r.test_domain===dom());
        show("Cross-domain inference","cross-domain-290",rows,
            r=>(r.architecture==="fno"?"FNO":"CNN-MLP")+" trained on "+(r.train_domain==="clean"?"clean":"corrected Gaussian")+" · seed 0",
            r=>r.inference_s_per_material);
    }
    if(!family||family===groupNames[1]){
        if(DB.zirong_jax290){
            const scopes=cohort==="all"?["benchmark300","benchmark_subset"]:cohort==="300"?["benchmark300"]:[];
            const branch=DB.zirong_jax290.rows.filter(r=>r.domain===dom()&&scopes.includes(r.scope));
            if(branch.length){
                tables.push('<h3>JAX differentiable solver · Zirong-JAX · 290 × 151</h3>'+
                    revisionTable(["Start","Solver cells","Currents","Materials","Median D (%)","Median t₊ RMSE","Mean fit time (s)"],
                        branch.map(r=>[r.start,r.protocol==="multistart"?290:580,r.currents,r.n,
                            num(r.D_median_pct,4),num(r.t_median_rmse,6),num(r.seconds_mean,1)])));
            }
            tables.push('<p><a href="#jax-290">Zirong-JAX results and cost definitions</a> · One current. Coverage is 255 of 300 for clean and 300 of 300 for corrected Gaussian observations.</p>');
        }
        const rows=(DB.jax290?.rows||[]).filter(r=>r.domain===dom());
        show("Local differentiable solver","jax-290",rows,r=>"JAX L-BFGS-B · "+(r.start==="center"?"center":"FNO")+" start",
            r=>r.mean_fit_s+r.mean_FNO_inference_s);
        if(rows.length<4)tables.push('<p><a href="#jax-290">Local 500-iteration solver coverage</a> · '+
            rows.length+' of 4 current-count and starting-point combinations have 300 completed local fits for this observation domain.</p>');
    }
    return tables.join("");
}
