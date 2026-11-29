// Figures read the same completed condition rows and cohorts as the accuracy tables.
(() => {
    const palette = ["#006b63", "#a74328"];
    const metrics = [["D", "D relative L₂ error (%)"], ["t", "t₊ RMSE (dimensionless)"]];
    const startOrder = ["center", "fno", "fno_ttt", "fno_derivatives"];
    const methodOrder = ["standard", "correction_w001", "correction_w1", "correction_w100"];
    const formats = {
        D: value => num(value, 2) + "%",
        t: value => num(value, 4)
    };
    const preferences = {inverse: {metric: "D", experiment: "TTT"}, pinn: {metric: "D", method: "standard", anchor: "0"}};

    function select(label, key, choices, value) {
        const options = choices.map(([id, text]) =>
            '<option value="'+esc(id)+'"'+(id===value?' selected':'')+'>'+esc(text)+'</option>').join("");
        return '<label>'+esc(label)+' <select data-key="'+key+'">'+options+'</select></label>';
    }

    function axisTicks(peak) {
        const approximate = (peak || 1)/4;
        const magnitude = 10 ** Math.floor(Math.log10(approximate));
        const step = [1,2,2.5,5,10].map(s=>s*magnitude).reduce((a,b)=>
            Math.abs(approximate-a)<Math.abs(approximate-b)?a:b);
        const count = Math.max(1,Math.ceil(peak/step));
        return Array.from({length:count+1},(_,i)=>step*i);
    }

    function chart(entries, metric, names, caption, chartId) {
        const values = entries.flatMap(entry=>entry.values.filter(Number.isFinite));
        if (!values.length) return "";
        const height = 65 + entries.length * 31;
        const ticks = axisTicks(Math.max(...values));
        const limit = ticks[ticks.length-1];
        const x = value => 165 + 360*value/limit;
        const fmt = formats[metric];
        const title = metrics.find(([key])=>key===metric)[1];
        const summary = entries.map(entry=>entry.label+", "+entry.values.map((v,i)=>
            names[i]+" "+(Number.isFinite(v)?fmt(v):"unavailable")).join(", ")).join(". ");
        let svg = '<svg viewBox="0 0 740 '+height+'" style="width:100%;min-width:550px;max-width:950px;display:block" '+
            'role="img" aria-labelledby="'+chartId+'-title '+chartId+'-desc" font-size="13" fill="#253c38">'+
            '<title id="'+chartId+'-title">'+esc(title+" · "+caption)+'</title><desc id="'+chartId+'-desc">'+esc(summary)+'</desc>'+
            '<text x="165" y="17" font-weight="600">'+esc(title)+'</text>';
        for (const tick of ticks) {
            const pos=x(tick);
            svg += '<line x1="'+pos+'" x2="'+pos+'" y1="32" y2="'+(height-22)+'" stroke="#d9e4e1"/>'+
                '<text x="'+pos+'" y="'+(height-4)+'" text-anchor="middle">'+
                esc(Number(tick.toPrecision(3)).toString())+'</text>';
        }
        const columns = [606, 708];
        names.forEach((name,i)=>{
            svg += '<text x="'+columns[i]+'" y="17" text-anchor="middle" fill="'+palette[i]+'" font-weight="600">'+esc(name)+'</text>';
        });
        entries.forEach((entry,i)=>{
            const y=45+31*i;
            const [a,b]=entry.values;
            svg+='<text x="152" y="'+(y+4)+'" text-anchor="end">'+esc(entry.label)+'</text>';
            if(Number.isFinite(a) && Number.isFinite(b))
                svg+='<line x1="'+x(a)+'" x2="'+x(b)+'" y1="'+y+'" y2="'+y+'" stroke="#8a9d98" stroke-width="2"/>';
            if(Number.isFinite(a))
                svg+='<circle cx="'+x(a)+'" cy="'+y+'" r="6" fill="white" stroke="'+palette[0]+'" stroke-width="2"/>';
            if(Number.isFinite(b))
                svg+='<rect x="'+(x(b)-3.7)+'" y="'+(y-3.7)+'" width="7.4" height="7.4" transform="rotate(45 '+x(b)+' '+y+')" fill="'+palette[1]+'"/>';
            entry.values.forEach((v,j)=>{
                svg+='<text x="'+columns[j]+'" y="'+(y+4)+'" text-anchor="middle" fill="'+palette[j]+'">'+
                    (Number.isFinite(v)?esc(fmt(v)):"—")+'</text>';
            });
        });
        return '<figure style="margin:0.8rem 0 1.4rem"><div style="overflow-x:auto" tabindex="0" role="region" aria-label="Scrollable accuracy plot">'+
            svg+'</svg></div><figcaption class="fineprint">'+esc(caption)+' Open circles mark “'+esc(names[0])+
            '” and filled diamonds mark “'+esc(names[1])+'”.</figcaption></figure>';
    }

    function validChoice(choices, preferred) {
        return choices.some(([value])=>value===preferred)?preferred:choices[0][0];
    }

    class AccuracyFigure extends HTMLElement {
        connectedCallback() {
            this.style.display="block";
            this.refresh();
            this.onchange=event=>{
                const key=event.target.dataset.key;
                if (!key) return;
                this.state[key]=event.target.value;
                this.refresh();
                this.querySelector('select[data-key="'+key+'"]')?.focus();
            };
        }

        display(heading, controls, figure) {
            this.innerHTML='<h4>'+esc(heading)+'</h4><div class="controls">'+controls+'</div>'+figure;
        }
    }

    class InverseFigure extends AccuracyFigure {
        get state() { return preferences.inverse; }
        refresh() {
            const experimentFilter=this.getAttribute("experiment");
            const rows=transportRows().filter(r=>r.experiment!=="PINN" && (!experimentFilter||r.experiment===experimentFilter) && r.seed===transportSeed && r.subsets[transportCohort]);
            if (!rows.length) { this.replaceChildren(); return; }
            const modes=[["TTT","Test-time training"],["Derivative inputs","Derivative inputs"]].filter(([id])=>rows.some(r=>r.experiment===id));
            if (!modes.length) { this.replaceChildren(); return; }
            const experiment=validChoice(modes,this.state.experiment);
            const metric=this.state.metric;
            const selected=rows.filter(r=>r.experiment===experiment).sort((a,b)=>
                (a.architecture==="fno"?0:1)-(b.architecture==="fno"?0:1) || a.currents-b.currents);
            const entries=selected.map(r=>{
                const score=r.subsets[transportCohort];
                const architecture=r.architecture==="fno"?"FNO":"CNN-MLP";
                return {label:architecture+" · "+r.currents+" current"+(r.currents===1?"":"s"),
                    values:[score["baseline_"+metric],score[metric]]};
            });
            const caption="Median over "+selected[0].subsets[transportCohort].n+" materials, seed "+transportSeed+
                ". Both predictions use each material’s observed concentration interval.";
            this.display("Observed-range accuracy",(modes.length>1?select("Comparison","experiment",modes,experiment):"")+select("Property","metric",metrics,metric),
                chart(entries,metric,["Baseline",experiment==="TTT"?"After TTT":"Derivatives"],caption,"transport-inverse"));
        }
    }

    function anchorKey(r) {
        return r.anchor===0?"0":r.anchor+"|"+r.reference_policy;
    }

    function anchorName(r) {
        if (r.anchor===0) return "α = 0";
        const reference=r.reference_policy==="start"?"own start":transportStart({start:r.reference_policy}) || r.reference_policy;
        return "α = "+r.anchor+" · "+reference;
    }

    class PinnFigure extends AccuracyFigure {
        get state() { return preferences.pinn; }
        refresh() {
            const filterMethod=this.getAttribute("method"),filterAnchor=this.getAttribute("anchor");
            const rows=transportRows().filter(r=>r.experiment==="PINN" && r.subsets["300"] && (!filterMethod||r.method===filterMethod) &&
                (filterAnchor===null||String(r.anchor)===filterAnchor));
            if (!rows.length) { this.replaceChildren(); return; }
            const methods=methodOrder.filter(id=>rows.some(r=>r.method===id)).map(id=>[id,rows.find(r=>r.method===id).label]);
            if (!methods.length) { this.replaceChildren(); return; }
            const method=validChoice(methods,this.state.method);
            const sameMethod=rows.filter(r=>r.method===method);
            const anchors=Array.from(new Map(sameMethod.map(r=>[anchorKey(r),anchorName(r)]))).sort(([a],[b])=>a.localeCompare(b));
            const anchor=validChoice(anchors,this.state.anchor);
            const selected=sameMethod.filter(r=>anchorKey(r)===anchor);
            const metric=this.state.metric;
            const entries=startOrder.filter(start=>selected.some(r=>r.start===start)).map(start=>{
                const match=count=>selected.find(r=>r.start===start&&r.currents===count);
                return {label:transportStart({start}),values:[1,3].map(count=>match(count)?.subsets["300"][metric])};
            });
            const caption="Final error after 500 updates on the same 300 materials. Each current count uses its own observed concentration interval.";
            this.display("Final accuracy by starting point",(filterMethod?"":select("Method","method",methods,method))+
                (filterAnchor!==null?"":select("Curve anchor","anchor",anchors,anchor))+select("Property","metric",metrics,metric),
                chart(entries,metric,["One current","Three currents"],caption,"transport-pinn"));
        }
    }

    if (!customElements.get("transport-inverse-figure")) customElements.define("transport-inverse-figure",InverseFigure);
    if (!customElements.get("transport-pinn-figure")) customElements.define("transport-pinn-figure",PinnFigure);
})();
