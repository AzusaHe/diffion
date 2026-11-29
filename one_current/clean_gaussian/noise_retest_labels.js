// For clean results, these labels describe the matching corrected Gaussian experiment.
function noiseRetestLabel(status, text) {
    return '<br><small class="noise-retest-label" data-status="'+status+'">'+esc(text)+'</small>';
}

function noiseMissingLabel(counts, total) {
    const when = counts.length===total ? "" : " at "+counts[0]+" current"+(counts[0]===1?"":"s");
    return noiseRetestLabel("missing","Corrected noise · not retested"+when);
}

function retestPrimaryRowLabel(one, three) {
    if (one.domain!=="clean" || !DB.corrected_noisy) return "";
    const rows=[one,three], revision=DB.corrected_noisy.revision;
    const matches=rows.map(r=>{
        if(r.arm) return DB.equal_budget.rows.find(q=>q.domain==="gaussian_noisy" && q.slug===r.slug
            && q.count===r.count && q.arm===r.arm && q.dataset_revision===revision);
        const q=DB.runs["gaussian_noisy__"+r.count+"__"+r.slug];
        return q?.meta.dataset_revision===revision ? q : undefined;
    });
    const missing=rows.filter((_,i)=>!matches[i]).map(r=>r.count);
    if(missing.length){
        const pilot=one.slug==="fno_ttt" && missing.length===rows.length && rows.every(r=>
            DB.equal_budget.rows.some(q=>q.domain==="gaussian_noisy" && q.count===r.count &&
                q.dataset_revision===revision && q.initialization_grid==="20x13" && q.slug.endsWith("_fno_ttt")));
        if(pilot) return noiseRetestLabel("partial","Corrected noise · pilot starts only (full TTT cohort not retested)");
        return noiseMissingLabel(missing,rows.length);
    }
    if(!one.arm) return "";
    const fine=one.slug.startsWith("pinn_fine_");
    const grids=[...new Set(matches.map(r=>r.observation_grid).filter(Boolean))];
    if(fine && grids.length===1 && grids[0]!=="40x104")
        return noiseRetestLabel("changed","Corrected noise · rerun at "+grids[0].replace("x"," × "));
    // The full bank contains the scientifically eligible fits, even when a smaller
    // display cohort is selected. Annotate only if the current view includes a gap.
    const gaps=rows.flatMap((r,i)=>{
        const ids=new Set(matches[i].observations.map(o=>o[0]));
        return observations(r).some(o=>!ids.has(o[0])) ?
            [ids.size+"/"+r.n+" eligible at "+r.count+" current"+(r.count===1?"":"s")] : [];
    });
    return gaps.length ? noiseRetestLabel("partial","Corrected noise · "+gaps.join(", ")) : "";
}

function retestFineRowLabel(rows) {
    if(!DB.corrected_noisy || !rows.length) return "";
    const noisy=rows[0].domain==="gaussian_noisy", all=DB.fine_df.conditions;
    const matches=rows.map(r=>all.find(q=>q.domain===(noisy?"clean":"gaussian_noisy") && q.optimizer===r.optimizer
        && q.start===r.start && q.currents===r.currents && (noisy||q.dataset_revision===DB.corrected_noisy.revision)));
    const missing=rows.filter((_,i)=>!matches[i]).map(r=>r.currents);
    if(!noisy && missing.length) return noiseMissingLabel(missing,rows.length);
    const changed=rows.find((r,i)=>matches[i]?.initialization_grid && matches[i].initialization_grid!==r.initialization_grid);
    if(!changed) return "";
    const alternative=matches[rows.indexOf(changed)];
    const corrected=(noisy?changed:alternative).initialization_grid.replace("x"," × ");
    const original=(noisy?alternative:changed).initialization_grid.replace("x"," × ");
    return noiseRetestLabel("changed","Corrected noise · "+corrected+" start (original "+original+")");
}
