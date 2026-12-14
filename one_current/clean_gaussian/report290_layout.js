// Structure the existing report before its embedded dataset and view scripts load.
(() => {
    const header = document.querySelector("body > header");
    const main = document.querySelector("body > main");
    const nav = main?.querySelector("nav.tabs");
    const content = document.getElementById("content");
    if (!header || !main || !nav || !content) return;

    const make = (tag, className, text) => {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text) node.textContent = text;
        return node;
    };
    const frame = make("div", "report-frame");
    const page = make("div", "report-page");
    const rail = make("aside", "report-rail");
    const mobileBar = make("div", "report-mobile-bar");
    const menu = make("button", "report-menu-button", "Sections");
    const mobileTitle = make("span", "report-mobile-title");
    const close = make("button", "report-close", "Close");
    const veil = make("div", "report-veil");
    const skip = make("a", "report-skip", "Skip to results");
    const desktopWidth = window.matchMedia("(min-width: 901px)");
    const buttons = new Map(Array.from(nav.querySelectorAll("button[data-tab]"), b=>[b.dataset.tab,b]));
    const groups = [
        ["Results", [["overview","Overview"],["accuracy","All accuracy"],["noise-retests","Noise retest status"],["cases","Individual materials"]]],
        ["290-grid experiments", [["transport-290","PINN refinement"],["ttt-290","Test-time training"],
            ["inverse-derivatives","Derivative inputs"],["cross-domain-290","Clean ↔ noise transfer"],
            ["jax-290","JAX differentiable solver"],["fine-grid","Derivative-free solvers"]]],
        ["Comparisons", [["noise","Effect of noise"],["grids","Grid resolution"],["seeds","Training seeds"],
            ["cost","Compute cost"],["trade","Accuracy vs. cost"]]],
        ["Earlier PINN studies", [["cv-300","300-material study"],["cv-budget","400 vs. 500 updates"],
            ["cv-width","Field network width"],["fine-cv","290-grid field networks"],["derivatives","Derivative loss"]]],
        ["Methods", [["pinn-workflows","PINN workflows"],["architecture","Network architecture"],["protocol","Data and schedules"]]]
    ];

    skip.href = "#content";
    content.tabIndex = -1;
    skip.addEventListener("click", e=>{
        e.preventDefault();
        content.focus({preventScroll:true});
        content.scrollIntoView({block:"start"});
    });
    header.before(skip,frame);
    frame.append(rail,page,veil);
    rail.id = "report-navigation";
    rail.setAttribute("aria-label","Report sections");
    menu.type = close.type = "button";
    menu.setAttribute("aria-controls",rail.id);
    menu.setAttribute("aria-expanded","false");
    menu.setAttribute("aria-label","Open report sections");
    close.setAttribute("aria-label","Close report sections");
    mobileBar.append(menu,mobileTitle);
    page.append(mobileBar,header,main);

    const railHead = make("div","report-rail-head");
    const brand = make("a","report-brand","DiffIon");
    brand.href = buttons.has("overview")?"#overview":"#accuracy";
    brand.setAttribute("aria-label","DiffIon report overview");
    railHead.append(brand,close);
    rail.append(railHead,nav);
    nav.setAttribute("aria-label","Report views");
    const placed = new Set();
    function group(label, items) {
        const visible = items.filter(([id])=>buttons.has(id));
        if (!visible.length) return;
        const section = make("div","report-nav-group");
        const name = make("span","report-nav-label",label);
        section.append(name);
        for (const [id,text] of visible) {
            const button=buttons.get(id);
            button.textContent=text;
            section.append(button);
            placed.add(id);
        }
        nav.append(section);
    }
    groups.forEach(([label,items])=>group(label,items));
    group("Other views",Array.from(buttons,([id,b])=>[id,b.textContent]).filter(([id])=>!placed.has(id)));

    const hero = header.querySelector("div");
    header.classList.add("report-mast");
    hero.className="report-mast-inner";
    header.querySelector("small")?.remove();
    const heading=header.querySelector("h1");
    heading.textContent="Electrolyte transport benchmark";
    const description=header.querySelector("p");
    description.textContent="Estimating diffusivity D(c) and transference number t₊(c) from concentration profiles.";
    const facts=main.querySelector(".numbers");
    if (facts) {
        facts.setAttribute("aria-label","Benchmark dataset");
        const cells=facts.querySelectorAll(":scope > div");
        if (cells.length===4) {
            cells[3].querySelector("b").textContent="1 or 3";
            cells[3].querySelector("span").textContent="currents per material";
        }
        hero.append(facts);
    }
    const filters=main.querySelector(":scope > .controls");
    filters?.classList.add("report-filters");
    const retestGuide=make("aside","report-retest-guide");
    retestGuide.id="noiseRetestGuide";
    retestGuide.hidden=true;
    content.before(retestGuide);
    const provenance=document.getElementById("revisionNotice");
    if (provenance) {
        const fold=make("details","report-source-note");
        fold.append(make("summary","","Observation sources"),provenance);
        content.after(fold);
    }
    if (!content.firstElementChild) {
        const loading=make("p","report-loading","Loading benchmark results…");
        loading.setAttribute("role","status");
        content.append(loading);
    }

    let open=false;
    function setOpen(next, restore=true) {
        open=Boolean(next && !desktopWidth.matches);
        frame.classList.toggle("report-menu-open",open);
        document.body.classList.toggle("report-menu-locked",open);
        menu.setAttribute("aria-expanded",String(open));
        page.inert=open;
        rail.inert=!desktopWidth.matches && !open;
        if (open) {
            rail.setAttribute("role","dialog");
            rail.setAttribute("aria-modal","true");
            (nav.querySelector('[aria-current="page"]') || close).focus();
        } else {
            rail.removeAttribute("role");
            rail.removeAttribute("aria-modal");
            if (restore && !desktopWidth.matches) menu.focus();
        }
    }
    menu.addEventListener("click",()=>setOpen(true));
    close.addEventListener("click",()=>setOpen(false));
    veil.addEventListener("click",()=>setOpen(false));
    desktopWidth.addEventListener("change",()=>setOpen(false,false));
    rail.addEventListener("keydown",e=>{
        if (!open) return;
        if (e.key==="Escape") {e.preventDefault();setOpen(false);return;}
        if (e.key!=="Tab") return;
        const focusable=Array.from(rail.querySelectorAll("a[href], button")).filter(n=>n.offsetParent!==null && !n.hidden);
        const first=focusable[0],last=focusable[focusable.length-1];
        if (e.shiftKey && document.activeElement===first) {e.preventDefault();last.focus();}
        if (!e.shiftKey && document.activeElement===last) {e.preventDefault();first.focus();}
    });
    rail.addEventListener("click",e=>{
        if (!e.target.closest("[data-tab],.report-brand")) return;
        if (open) {setOpen(false,false);content.focus({preventScroll:true});}
        window.scrollTo(0,0);
    });
    setOpen(false,false);

    let previous="";
    function syncView() {
        const active=nav.querySelector('button[aria-pressed="true"]');
        if (!active) return;
        const id=active.dataset.tab;
        if (id!==previous) {
            if (previous) window.scrollTo(0,0);
            buttons.get(previous)?.removeAttribute("aria-current");
            active.setAttribute("aria-current","page");
            mobileTitle.textContent=active.textContent;
            frame.dataset.reportView=id;
            previous=id;
        }
        nav.querySelectorAll(".report-nav-group").forEach(g=>{
            const empty=!g.querySelector("button:not([hidden])");
            if (g.hidden!==empty) g.hidden=empty;
        });
        for (const scroll of content.querySelectorAll(".scroll")) {
            if (scroll.scrollWidth>scroll.clientWidth+2) {
                scroll.tabIndex=0;
                scroll.setAttribute("role","region");
                if (!scroll.hasAttribute("aria-label")) scroll.setAttribute("aria-label","Scrollable results table");
            } else {
                scroll.removeAttribute("tabindex");
                scroll.removeAttribute("role");
                if (scroll.getAttribute("aria-label")==="Scrollable results table") scroll.removeAttribute("aria-label");
            }
        }
    }
    let queued=false;
    function schedule() {
        if (!queued) {
            queued=true;
            requestAnimationFrame(()=>{queued=false;syncView();});
        }
    }
    new MutationObserver(schedule).observe(content,{childList:true,subtree:true});
    new MutationObserver(schedule).observe(nav,{attributes:true,subtree:true,attributeFilter:["aria-pressed","hidden"]});
    window.addEventListener("resize",schedule);
    window.addEventListener("DOMContentLoaded",schedule,{once:true});
    window.addEventListener("error",()=>{
        const loading=content.querySelector(".report-loading");
        if (loading) loading.textContent="The results could not be loaded. Reopen the complete HTML report.";
    });
    schedule();
})();
