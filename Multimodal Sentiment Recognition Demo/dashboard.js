"use strict";
const $ = id => document.getElementById(id);
const A=window.Analytics,labels=A.labels,datasets=window.BUNDLED_DATA;
const emptyFilters=()=>({search:"",category:"",target:"",sentiment:"",sentimentSource:"student",outcome:"all",transition:"",paper:false});
const state={scenario:"social",provider:"dasco",view:"records",row:null,page:0,filters:emptyFilters(),online:false,engine:false,dasco:false,raw:false,busy:false,stop:false,lastRun:null};
const outputs=new Map(),scopedTargets=new Map(),targetRequests=new Set();
const dataset=()=>datasets[state.scenario];
const activeRows=()=>state.view==="aspects"?(dataset().aspect_records||[]):dataset().records;
const key=row=>JSON.stringify([state.scenario,state.provider,row.id,row.target,row.text,row.image]);
const result=row=>outputs.get(key(row))||(state.provider==="dasco"?row.history:state.provider==="dasco_live"?row.dasco_history:state.provider==="qwen_raw"?row.qwen_raw_history:row.feature_history)||null;
const argmax=A.argmax,pct=n=>n==null?"—":`${(n*100).toFixed(1)}%`,pp=n=>n==null?"—":`${n>=0?"+":""}${(n*100).toFixed(1)} pp`,signed=n=>`${n>=0?"+":""}${n.toFixed(5)}`,softmax=A.probabilities;
function node(tag,text,className){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(className)e.className=className;return e;}
function status(text){$("feedback").textContent=displayModelText(text);;}
const filtered=()=>A.filter(activeRows(),state.filters,result);
const visible=()=>filtered().slice(state.page*100,state.page*100+100);
function canRun(row){if(state.provider==="qwen_raw")return !!row?.text&&!!row?.target?.trim()&&!!row?.image&&state.online&&state.raw;return !!row?.prepared&&(!row.dynamicTarget||state.provider==="dasco_live")&&(state.provider==="dasco"?!!row.history:state.online&&(state.provider==="dasco_live"?state.dasco:state.engine));}
function batchRows(){const mode=$("batch-scope").value;return mode==="page"?visible():filtered().filter(r=>mode!=="missing"||!A.paired(result(r)));}
function bars(id,rows){$(id).replaceChildren(...rows.map(([name,value,display])=>{const e=node("div",undefined,"metric-bar"),track=node("div",undefined,"bar-track"),fill=node("i");fill.style.width=`${Math.max(0,Math.min(100,value))}%`;track.append(fill);e.append(node("span",name),track,node("strong",display??`${value.toFixed(1)}%`));return e;}));}
function matrix(id,counts,interactive){
 const table=$(id);table.replaceChildren();const head=node("tr");head.append(node("th","↓ actual / predicted →"));labels.forEach(l=>head.append(node("th",l)));table.append(head);
 counts.forEach((values,i)=>{const tr=node("tr");tr.append(node("th",labels[i]));values.forEach((count,j)=>{const td=node("td"),el=node(interactive?"button":"span",String(count));if(interactive){el.type="button";el.disabled=state.busy||count===0;el.dataset.transition=`${i}-${j}`;el.setAttribute("aria-label",`${labels[i]} to ${labels[j]}: ${count}`);el.onclick=()=>{state.filters.transition=`${i}-${j}`;state.page=0;render();};}if(i===j)td.className="diagonal";td.append(el);tr.append(td);});table.append(tr);});
 table.querySelector('th').textContent=interactive?"Teacher ↓ / GRC →":"Gold ↓ / prediction →";
}
function drillGroup(name){if(state.busy)return;state.filters[$("group-mode").value]=name;state.page=0;syncFilterValues();render();}
function renderStats(){
 const rows=filtered(),s=A.summarize(rows,result),groupField=$("group-mode").value,groups=A.groups(rows,result,groupField),mode=$("distribution-mode").value;
 $("metric-total").textContent=s.total.toLocaleString();$("metric-predicted").textContent=s.predicted.toLocaleString();$("metric-changes").textContent=s.changed;$("metric-accuracy").textContent=pct(s.student.accuracy);$("accuracy-scope").textContent=`GRC accuracy · n=${s.student.n}`;
 $("filter-scope").textContent=`${s.total} / ${activeRows().length} targets · ${s.reviews} distinct reviews/posts`;
 $("coverage-scope").textContent=`Prediction coverage ${pct(s.coverage)} · ${s.missing} without paired outputs. All charts use these ${s.total} filtered targets, across every page.`;
 $("teacher-accuracy").textContent=pct(s.teacher.accuracy);$("accuracy-delta").textContent=pp(s.delta_accuracy);$("corrected-count").textContent=s.corrected??"—";$("harmed-count").textContent=s.harmed??"—";
 $("corrected-card").disabled=state.busy||!s.corrected;$("harmed-card").disabled=state.busy||!s.harmed;
 $("f1-scope").textContent=s.student.n?`Macro-F1 (3 classes) · Teacher ${pct(s.teacher.macro_f1)} / GRC ${pct(s.student.macro_f1)} · Both correct ${s.stable_correct}, both wrong ${s.stable_wrong}.`:"No target-level labels: Accuracy, Macro-F1, Corrected and Harmed are unavailable. Review stars are never used as target labels.";
 $("metrics-scope").textContent=s.student.n?`Evaluation: ${s.student.n} labelled targets with paired outputs. Teacher ${pct(s.teacher.accuracy)} · Corrected ${s.corrected} · Harmed ${s.harmed}.`:`No labelled pairs in this filter. Prediction changes describe model behaviour, not verified corrections.`;
 const dist=s.distributions[mode];bars("distribution-bars",labels.map((l,i)=>[l,dist.n?dist.counts[i]/dist.n*100:0,`${dist.counts[i]} · ${pct(dist.n?dist.counts[i]/dist.n:null)}`]));
 $("distribution-scope").textContent=`${dist.n} ${mode==="labels"?"annotated":"predicted"} targets / ${s.total} filtered. ${dist.n?"":"No data for this distribution."}`;
 $("aspect-bars").replaceChildren(...groups.map(g=>{const wrapper=node("div",undefined,"category-row"),dist=g.distributions[mode],button=node("button",`${g.name} · ${g.total} targets`,"group-link");button.disabled=state.busy;button.onclick=()=>drillGroup(g.name);wrapper.append(button);const track=node("div",undefined,"category-track");dist.counts.forEach((count,i)=>{const part=node("i");part.dataset.label=labels[i];part.style.width=`${count/Math.max(dist.n,1)*100}%`;part.title=`${labels[i]}: ${count} / ${dist.n}`;track.append(part);});wrapper.append(track,node("small",dist.n?`Positive ${dist.counts[0]} · Neutral ${dist.counts[1]} · Negative ${dist.counts[2]} · n=${dist.n}`:"No labels / predictions for this distribution"));return wrapper;}));
 if(!groups.length)$("aspect-bars").append(node("p","No targets match the current filters.","hint"));
 const body=$("aspect-summary").querySelector('tbody');body.replaceChildren(...groups.map(g=>{const tr=node("tr"),cell=node("td"),b=node("button",g.name,"group-link");b.disabled=state.busy;b.onclick=()=>drillGroup(g.name);cell.append(b);tr.append(cell);[g.total,g.predicted,g.student.n,pct(g.teacher.accuracy),pct(g.student.accuracy),pp(g.delta_accuracy),g.corrected??"—",g.harmed??"—",g.changed].forEach(x=>tr.append(node("td",String(x))));return tr;}));
 matrix("transition-matrix",s.transitions,true);matrix("confusion-matrix",s[$("confusion-model").value].confusion,false);$("confusion-matrix").hidden=!s.student.n;
 $("transition-scope").textContent=`${s.predicted} paired predictions · ${s.changed} changed · ${s.unchanged} unchanged.`;
 $("confusion-scope").textContent=s.student.n?`n=${s.student.n} labelled pairs. Missing outputs and unlabelled targets are excluded.`:"Unavailable: no labelled pairs in this filter.";
 $("aggregate-timing").textContent=s.timing.n?`Recorded image/text forward time: mean ${s.timing.mean_ms.toFixed(1)} ms across ${s.timing.n} timed targets. Other targets have no comparable per-target timing. Historical timings are not measurements of this browsing session.`:"No per-target forward timings for this selection. Batch execution reports API time and browser wall time separately.";
 $("provenance-scope").textContent=`Output provenance: ${Object.entries(s.modes).map(([k,v])=>`${k}: ${v}`).join(' · ')||"none"}. Counts refer to loaded target records, not the full source dataset.`;
 $("transition-filter-note").textContent=state.filters.transition?`Transition filter: ${state.filters.transition.split('-').map(n=>labels[Number(n)]).join(' → ')}. Reset filters to clear.`:"Click a matrix cell, aspect or correction count to inspect its records.";
 $("export-csv").disabled=state.busy||!rows.length;$("export-report").disabled=state.busy;
}
function renderTable(){
 const all=filtered();state.page=Math.max(0,Math.min(state.page,Math.max(0,Math.ceil(all.length/100)-1)));
 $("records-table").replaceChildren(...visible().map(r=>{const b=node("button",undefined,"record-button"+(state.row?.id===r.id?" active":""));b.dataset.id=r.id;b.type="button";b.disabled=state.busy;const name=node("span",r.target||"Select target","record-target");name.append(node("small",r.id));const v=result(r);b.append(name,node("span",r.text),node("span",A.paired(v)?`${labels[argmax(v.teacher)]} → ${labels[argmax(v.student)]}`:"Not predicted","record-result"));b.onclick=()=>selectRow(r);return b;}));
 if(!all.length)$("records-table").append(node("p","No matching targets. Reset filters or create an aspect analysis.","empty"));
 $("page-label").textContent=all.length?`${state.page*100+1}–${Math.min((state.page+1)*100,all.length)} / ${all.length}`:"0 records";
 $("records-scope").textContent=`${all.length} filtered targets. Charts and exports include every filtered page; each page shows up to 100.`;
 $("prev-page").disabled=state.busy||state.page===0;$("next-page").disabled=state.busy||(state.page+1)*100>=all.length;
 const chosen=batchRows(),runnable=chosen.filter(canRun).length;
 $("batch-button").disabled=state.busy||!runnable;$("batch-button").textContent=state.busy?"Running…":`${state.provider==="dasco"?"Replay":"Run"} ${$("batch-scope").selectedOptions[0].textContent.toLowerCase()} (${runnable})`;
 $("create-aspect").disabled=state.busy||!all.length;
}
function probabilities(teacher,student){
 const t=softmax(teacher),s=softmax(student);
 $("probability-bars").replaceChildren(...labels.map((l,i)=>{const e=node("div",undefined,"prob-row"),track=node("div",undefined,"dual-track"),a=node("i"),b=node("i");a.style.width=`${t[i]*100}%`;b.style.width=`${s[i]*100}%`;track.append(a,b);e.append(node("span",l),track,node("strong",`${pct(t[i])} / ${pct(s[i])}`));return e;}));
}
function safeImage(value){if(typeof value!=="string")return "";if(/^assets\/[\w./-]+$/.test(value)&&!value.includes(".."))return value;try{const u=new URL(value);return ["https:","http:"].includes(u.protocol)?u.href:"";}catch{return "";}}
function sentiment(id,value){$(id).textContent=value;$(id).dataset.sentiment=value;}
function renderReplay(){const r=state.row&&result(state.row);if(!r)return;const scale=Number($("residual-slider").value)/100;const logits=r.teacher.map((v,i)=>v+scale*r.applied_residual[i]);probabilities(r.teacher,logits);$("residual-value").textContent=pct(scale);$("replay-label").textContent=`Analysis preview: ${labels[argmax(logits)]} at ${pct(scale)} of the fixed correction. Official result: ${labels[argmax(r.student)]}.`;}


function renderPredictionRefinement(r, row) {
    const panel = $("prediction-refinement");

    if (!row || !A.paired(r)) {
        panel.hidden = true;
        return;
    }

    panel.hidden = false;

    const t = argmax(r.teacher);
    const s = argmax(r.student);

    // Use the ground-truth class whenever available.
    const hasGold = A.validLabel(row.label);
    const k = hasGold ? row.label : s;
    const polarity = labels[k];

    // Compare probabilities for the same sentiment class.
    const before = softmax(r.teacher)[k];
    const after = softmax(r.student)[k];

    const changed = t !== s;

    // Dynamic probability titles.
    $("refine-teacher-title").textContent =
        `Frozen Teacher: ${polarity} probability`;

    $("refine-student-title").textContent =
        `GRC: ${polarity} probability`;

    $("refine-teacher-prob").textContent = pct(before);
    $("refine-student-prob").textContent = pct(after);

    $("refine-probability-change").textContent =
        pp(after - before);

    $("refine-class-change").textContent = changed
        ? `Yes (${labels[t]} → ${labels[s]})`
        : "No";

    // Evaluate the prediction outcome.
    let outcome;
    let type = "neutral";

    if (!hasGold) {

        outcome = changed
            ? "Changed (unlabelled)"
            : "Unchanged (unlabelled)";

    } else if (t !== k && s === k) {

        outcome = "Corrected";
        type = "positive";

    } else if (t === k && s !== k) {

        outcome = "Harmed";
        type = "negative";

    } else if (t === k && s === k) {

        outcome = "Correct prediction preserved";
        type = "positive";

    } else {

        outcome = changed
            ? "Changed but still incorrect"
            : "Incorrect prediction unchanged";
    }

    $("refine-outcome").textContent = outcome;
    $("refine-outcome").dataset.outcome = type;

    $("refine-probability-label").textContent = hasGold
        ? `Reference: ground truth (${polarity}). Official model outputs.`
        : `Reference: GRC predicted class (${polarity}); ground truth unavailable.`;
}



function displayModelText(value) {
    return String(value ?? "")

        .replace(
            /Qwen2\.5-VL-3B \+ TCE transfer/g,
            "GRC (Qwen2.5-VL-3B) · cross-domain transfer"
        )

        .replace(
            /DASCO \+ TCE/g,
            "GRC (DASCO)"
        )

        .replace(
            /Qwen \+ TCE/g,
            "GRC (Qwen2.5-VL-3B)"
        )

        .replace(
            /TCE-MASC/g,
            "GRC"
        )

        .replace(
            /No recorded TCE output/g,
            "No recorded model output"
        )

        .replace(
            /trained utility\/gate\/adapter/g,
            "trained Residual Utility Estimator, Gating Module, and Logit Residual Generator"
        );
}

function predictionNote(r) {

    if (!r) {
        return "This record has no model prediction. " +
               "Data and annotations remain available for inspection.";
    }

    const mode = r.mode || "";

    const detail = mode.includes("raw_qwen")
        ? "Four Qwen forwards + trained correction modules. Product/hotel results use Twitter-trained transfer weights; not domain fine-tuning."

        : mode.includes("features")
        ? "Teacher scores and input features are frozen; only the trained adapter is recomputed online."

        : mode === "live_dasco"
        ? "DASCO text/query backbone and correction modules recomputed using official image tokens. CLIP image extraction is cached."

        : mode === "historical_dasco_retrained"
        ? "Saved direct outputs of the newly trained GRC (DASCO) checkpoint."

        : "Verified paper-case replay; not a fresh encoder run.";

    return `${displayModelText(r.source)}. ${detail}`;
}


function renderDetail(){
 const row=state.row;$("detail").hidden=!row;$("overview").hidden=!!row;$("filter-panel").hidden=!!row;$("aspect-builder").hidden=!!row;if(!row)return;
 const r=result(row);$("sample-id").textContent=row.id;$("post-text").textContent=row.text;
 $("sample-source").textContent=`${row.source||"User import"}${row.rating?` · Review rating: ${row.rating}/5 (not a target label)`:""}`;
 if(row.target_source)$("sample-source").textContent+=` · ${row.target_source}${row.target_evidence?.length?` · matched words: ${row.target_evidence.join(', ')}`:""}`;
 $("save-target").hidden=!row.dynamicTarget;$("save-target").disabled=state.busy;
 const src=safeImage(row.image);$("sample-image").hidden=!src;$("sample-image").src=src||"";
 $("image-note").textContent=src?(src.startsWith("http")?"Source image URL · requires network access":"Bundled original image"):"No image supplied";
 $("target-input").value=row.target;$("target-input").disabled=state.busy;
 const related=[...dataset().records,...(dataset().aspect_records||[])].filter(x=>x.group===row.group);$("target-options").replaceChildren(...[...new Set(related.map(x=>x.target))].filter(Boolean).map(t=>new Option(t,t)));
 $("target-hint").textContent=state.provider==="qwen_raw"?"Enter the aspect to analyse. The raw image and target text are processed again; new targets have no inherited label.":state.provider==="dasco_live"&&state.dasco?"Choose an annotated target or a stored noun span. Additional nouns have no ground-truth sentiment label.":row.prepared?"Choose an annotated target from this post. Prepared features are target-specific.":"No trained model/features for this input. A new target requires full image-text inference assets.";
 loadTargetOptions(row);
 $("run-button").disabled=state.busy||!canRun(row);$("run-button").textContent=state.busy?"Running…":state.provider==="dasco"?"Replay recorded result →":state.provider==="dasco_live"?"Run GRC (DASCO) →":state.provider==="qwen_raw"?"Run image + text →":"Run feature adapter →";
 sentiment("ground-truth",Number.isInteger(row.label)?labels[row.label]:"Unavailable");
 sentiment("teacher-prediction",r?labels[argmax(r.teacher)]:"—");sentiment("tce-prediction",r?labels[argmax(r.student)]:"—");
 $("prediction-status").textContent=r?(r.mode==="live_raw_qwen"?"Live image + text output":r.mode==="historical_raw_qwen"?"Recorded image + text output":r.mode==="live_features"?"Live adapter output":r.mode==="live_dasco"?"Live DASCO output":"Historical output"):"Model unavailable";
$("result-note").textContent = predictionNote(r);
 $("analysis").hidden=!r;$("probability-bars").replaceChildren();renderPredictionRefinement(r, row);if(!r)return;
 $("repair-score").textContent=pct(r.utility[2]);$("confidence-score").textContent=r.confidence.toFixed(5);$("gate-score").textContent=r.gate.toFixed(6);
 $("gate-equation").textContent=`${r.utility[2].toFixed(5)} × ${r.confidence.toFixed(5)} = ${r.gate.toFixed(6)}`;
 function usesPaperUtility(r) {
    const names = r.utility_labels;

    return Array.isArray(names)
        && names.length === 3
        && names[0] === "Trust"
        && ["Uncertain", "Uncertainty"].includes(names[1])
        && ["Repair", "Correction"].includes(names[2]);
 }
 const standardUtility = usesPaperUtility(r);

 const displayLabels = standardUtility
    ? ["Trust", "Uncertainty", "Correction"]
    : r.utility_labels;

 bars(
    "utility-bars",
    r.utility.map((v, i) => [
        displayLabels[i],
        v * 100
    ])
 );

$("utility-note").textContent = standardUtility

    ? "The Residual Utility Estimator predicts Trust, Uncertainty, and Correction " +
      "under supervision derived from frozen teacher predictions. " +
      "The third output serves as a learned signal for regulating residual utility. " +
      "Due to joint optimization with downstream objectives, " +
      "this output should not be interpreted as a calibrated probability of teacher errors."

    : (r.utility_note ||
       "This checkpoint uses a different utility state definition.");

 $("residual-table").replaceChildren(...labels.map((l,i)=>{const tr=node("tr");tr.append(node("td",l),node("td",signed(r.raw_residual[i])),node("td",signed(r.applied_residual[i])));return tr;}));
 $("internals-note").textContent =
    displayModelText(r.internals_source);
 $("residual-slider").value=100;renderReplay();
}
function loadTargetOptions(row){
 if(state.provider!=="dasco_live"||!state.dasco||state.scenario!=="social")return;
 const update=()=>{if(state.row?.id!==row.id||state.provider!=="dasco_live")return;$("target-options").replaceChildren(...scopedTargets.get(row.id).map(x=>new Option(`${x.target}${x.annotated?"":" · additional noun (unlabelled)"}`,x.target)));};
 if(scopedTargets.has(row.inference_id||row.id)){if(!scopedTargets.has(row.id))scopedTargets.set(row.id,scopedTargets.get(row.inference_id));update();return;}
 if(targetRequests.has(row.id))return;
 targetRequests.add(row.id);
 fetch(`/api/targets?id=${encodeURIComponent(row.inference_id||row.id)}`).then(async response=>{const body=await response.json();if(!response.ok)throw new Error(body.error);scopedTargets.set(row.id,body.targets);update();}).catch(error=>status(`Target scopes unavailable: ${error.message}`)).finally(()=>targetRequests.delete(row.id));
}
function selectRow(row){state.row=row;renderTable();renderDetail();window.scrollTo({top:0,behavior:"instant"});}
function syncFilterValues(){
 const bindings={"search-input":"search","category-filter":"category","target-filter":"target","sentiment-filter":"sentiment","sentiment-source":"sentimentSource","outcome-filter":"outcome"};
 for(const [id,field] of Object.entries(bindings))$(id).value=state.filters[field];$("paper-cases").checked=state.filters.paper;
}
function refreshFilterOptions(){
 const rows=activeRows();for(const [id,field,title] of [["category-filter","category","All categories"],["target-filter","target","All targets / aspects"]]){
  const values=[...new Set(rows.map(r=>field==="category"?A.category(r):r.target).filter(Boolean))].sort((a,b)=>a.localeCompare(b));$(id).replaceChildren(new Option(title,""),...values.map(v=>new Option(v,v)));
 }
 syncFilterValues();
}
function resetFilters(){state.filters=emptyFilters();state.page=0;syncFilterValues();}
function renderBatch(){
 const job=state.lastRun;$("batch-panel").hidden=!job||job.scenario!==state.scenario;if(!job)return;
 $("batch-title").textContent=`${job.status} · ${job.provider} · ${job.view}`;
 $("batch-counts").textContent=`${job.processed}/${job.queued} processed · ${job.success} succeeded · ${job.errors.length} failed · ${job.skipped} unavailable · ${job.queued-job.processed} not run`;
 $("batch-progress").max=Math.max(1,job.queued);$("batch-progress").value=job.processed;
 $("batch-timing").textContent=`Browser wall time ${(job.wallMs/1000).toFixed(2)} s · ${job.timed?`API execution ${(job.apiMs/1000).toFixed(2)} s`:"Historical replay: no model execution time"}. Queue fixed at launch (${job.selected} selected); new predictions cannot remove targets from this batch. ${job.provider==="qwen_raw"?"API time includes image fetch and forward, excludes first model load.":"DASCO time excludes CLIP image extraction; frozen-feature time covers only the adapter."}`;
 $("batch-errors").hidden=!job.errors.length;$("batch-error-list").replaceChildren(...job.errors.map(e=>node("li",`${e.id} · ${e.target}: ${displayModelText(e.error)}`)));
 $("stop-button").hidden=!state.busy;$("stop-button").disabled=state.stop;$("stop-button").textContent=state.stop?"Stopping after current batch…":"Stop after current batch";
}
function render(){
 renderStats();renderTable();renderDetail();renderBatch();
 for(const id of ['model-select','analysis-view','batch-scope','upload-input','search-input','category-filter','target-filter','sentiment-filter','sentiment-source','outcome-filter','reset-filters','new-aspect','new-aspect-category'])$(id).disabled=state.busy;
 $("paper-cases").disabled=state.busy||state.scenario!=="social"||state.view!=="records";
 document.querySelectorAll('[data-scenario]').forEach(b=>b.disabled=state.busy);
}
function switchScenario(s){
 if(state.busy)return;state.scenario=s;state.view="records";state.row=null;resetFilters();
 if(s!=="social"&&(state.raw||datasets[s].records.some(r=>r.qwen_raw_history))){state.provider="qwen_raw";}else if(s==="social"&&datasets.social.records.some(r=>r.dasco_history)){state.provider="dasco_live";}
 $("model-select").value=state.provider;$("analysis-view").value=state.view;$("dataset-select").replaceChildren(new Option(dataset().name,s));
 $("scenario-note").textContent=displayModelText(dataset().note);$("dataset-source").href=dataset().source||"#";$("dataset-source").hidden=!dataset().source;
 $("distribution-mode").value=dataset().records.some(r=>A.validLabel(r.label))?"labels":"student";
 document.querySelectorAll('[data-scenario]').forEach(b=>{b.classList.toggle('active',b.dataset.scenario===s);b.setAttribute('aria-pressed',String(b.dataset.scenario===s));});refreshFilterOptions();status("");render();
}
function changeView(view){
 if(state.busy)return;state.view=view;state.row=null;$("analysis-view").value=view;resetFilters();refreshFilterOptions();
 if(view==="aspects"&&!activeRows().some(r=>result(r)||canRun(r))&&(state.raw||activeRows().some(r=>r.qwen_raw_history))){state.provider="qwen_raw";$("model-select").value="qwen_raw";}
 $("distribution-mode").value=activeRows().some(r=>A.validLabel(r.label))?"labels":"student";
 $("scenario-note").textContent=view==="aspects"? "Aspect analyses: each review–target pair is a separate model input. Keyword suggestions and user targets are not gold annotations. The same review may contribute to several aspects."
    : displayModelText(dataset().note);
 render();
}
function requestId(row){return state.provider==="dasco_live"?(row.inference_id||row.id):row.id;}
async function run(selected){
 if(state.busy)return;const selection=[...selected],rows=selection.filter(canRun);if(!rows.length){status("No runnable targets in this selection.");return;}
 state.busy=true;state.stop=false;
 const started=performance.now(),job=state.lastRun={status:"Running",scenario:state.scenario,provider:state.provider,view:state.view,filters:{...state.filters},selected:selection.length,queued:rows.length,skipped:selection.length-rows.length,processed:0,success:0,errors:[],apiMs:0,wallMs:0,timed:false,startedAt:new Date().toISOString()};render();
 const max=state.provider==="qwen_raw"?4:25;const chunks=[];let chunk=[];
 for(const row of rows){if(chunk.length>=max||chunk.some(r=>requestId(r)===requestId(row))){chunks.push(chunk);chunk=[];}chunk.push(row);}if(chunk.length)chunks.push(chunk);
 try{
  for(const chunk of chunks){
   if(state.stop)break;
   status(`Running ${job.processed+1}–${job.processed+chunk.length} / ${rows.length} targets…`);
   let body;
   try{
    if(!state.online){body={results:chunk.map(r=>({id:requestId(r),result:result(r)})),elapsed_ms:null};}
    else{
     const response=await fetch('/api/infer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({provider:state.provider,domain:state.scenario,records:chunk.map(r=>({id:requestId(r),target:r.target,text:r.text,image:r.image}))})});
     body=await response.json();if(!response.ok)throw new Error(body.error||'Inference failed');if(!Array.isArray(body.results))throw new Error('Invalid inference response');
    }
   }catch(error){job.errors.push(...chunk.map(r=>({id:r.id,target:r.target,error:error.message})));job.processed+=chunk.length;throw error;}
   for(const row of chunk){const item=body.results.find(r=>r.id===requestId(row));if(item?.result&&A.paired(item.result)){outputs.set(key(row),item.result);job.success++;}else job.errors.push({id:row.id,target:row.target,error:item?.error||'No valid paired output returned'});}
   job.processed+=chunk.length;if(Number.isFinite(body.elapsed_ms)){job.timed=true;job.apiMs+=body.elapsed_ms;}job.wallMs=performance.now()-started;render();
  }
  job.status=state.stop&&job.processed<job.queued?"Stopped":job.errors.length?"Completed with errors":"Completed";
  status(`${job.timed?"Recomputed":"Replayed"} ${job.success} targets · ${job.status} · ${job.errors.length} failed · ${job.skipped} unavailable. Browser wall time ${((performance.now()-started)/1000).toFixed(2)} s.`);
 }catch(error){job.status="Failed";status(`Batch stopped: ${error.message}. Completed outputs are retained; inspect failed IDs below.`);}
 finally{job.wallMs=performance.now()-started;state.busy=false;state.stop=false;render();}
}
let analysisCounter=0;
function addAspect(row,target,category,source){
 const items=dataset().aspect_records||(dataset().aspect_records=[]),parent=row.parent_id||row.id;
 const existing=items.find(r=>(r.parent_id||r.id)===parent&&A.normalize(r.target)===A.normalize(target));if(existing)return {row:existing,added:false};
 const item={...row,id:`analysis-${Date.now()}-${analysisCounter++}`,parent_id:parent,inference_id:row.inference_id||row.id,target,category:category||target,label:null,history:null,teacher_only:null,feature_history:null,dasco_history:null,qwen_raw_history:null,target_source:source,target_evidence:[],prepared:false,dynamicTarget:false};
 items.push(item);return {row:item,added:true};
}
function createAspect(){
 const target=$("new-aspect").value.trim(),category=$("new-aspect-category").value.trim();if(!target){status("Enter an aspect to analyse first.");$("new-aspect").focus();return;}
 const reviews=new Map();for(const row of filtered())if(!reviews.has(A.reviewKey(row)))reviews.set(A.reviewKey(row),row);
 let added=0;for(const row of reviews.values())added+=Number(addAspect(row,target,category,"User-defined analysis target; no inherited gold label").added);
 if(state.raw){state.provider='qwen_raw';$("model-select").value='qwen_raw';}changeView('aspects');state.filters.target=target;syncFilterValues();render();status(`Created ${added} new targets from ${reviews.size} distinct reviews (${reviews.size-added} already existed). Select Qwen raw image transfer and run; no old sentiment outputs or labels were copied.`);
}
function saveTarget(){
 if(!state.row?.dynamicTarget)return;const old=state.row,r=result(old),saved=addAspect(old,old.target,old.category,"User-defined analysis target; no inherited gold label");
 if(state.provider==="dasco_live"){saved.row.prepared=true;saved.row.dynamicTarget=true;}
 if(r)outputs.set(key(saved.row),r);state.row=saved.row;refreshFilterOptions();render();status('Saved this target to Aspect analyses. Its prediction is kept for the current model; gold label remains unavailable.');
}
function editTarget(){
 if(!state.row)return;const target=$("target-input").value.trim(),existing=[...dataset().records,...(dataset().aspect_records||[])].find(r=>r.group===state.row.group&&A.normalize(r.target)===A.normalize(target));
 if(existing){state.row=existing;renderDetail();status('Selected this target and its own prediction/label.');return;}
 const available=(state.provider==="qwen_raw"&&state.raw&&!!target)||(state.provider==="dasco_live"&&state.dasco&&scopedTargets.get(state.row.inference_id||state.row.id)?.some(x=>A.normalize(x.target)===A.normalize(target)));
 state.row={...state.row,target,prepared:!!available,dynamicTarget:true,history:null,feature_history:null,dasco_history:null,qwen_raw_history:null,label:null,target_source:"User-defined analysis target; no inherited gold label",target_evidence:[]};renderDetail();status(available?'New target confirmed. Run the model, then save it to Aspect analyses to include it in dataset statistics.':'New target has no compatible model/scope in this mode. Old predictions and labels were cleared.');
}
function report(){const rows=filtered();return {schema_version:1,generated_at:new Date().toISOString(),dataset:dataset().name,scenario:state.scenario,model:state.provider,view:state.view,filters:{...state.filters},scope:{unit:'target records',loaded_targets:activeRows().length,filtered_targets:rows.length,distinct_reviews:new Set(rows.map(A.reviewKey)).size},summary:A.summarize(rows,result),loaded_baseline:A.summarize(activeRows(),result),group_by:$("group-mode").value,groups:A.groups(rows,result,$("group-mode").value),latest_batch:state.lastRun?.scenario===state.scenario?state.lastRun:null,records:rows.map(r=>({...r,prediction:result(r)})),notes:['No gold label is inferred from a review rating.','Keyword suggestions are target proposals, not aspect annotations.','Statistics count target records; one review may have multiple targets.','Only paired labelled targets enter accuracy/F1/correction metrics.','Residual scaling previews do not alter official results.']};}
function download(name,content,type){const url=URL.createObjectURL(new Blob([content],{type})),a=node('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}
for(const b of document.querySelectorAll('[data-scenario]'))b.onclick=()=>switchScenario(b.dataset.scenario);
$("model-select").onchange=e=>{state.provider=e.target.value;state.row=null;status('');render();};
$("analysis-view").onchange=e=>changeView(e.target.value);
for(const id of ['distribution-mode','group-mode','confusion-model'])$(id).onchange=renderStats;
for(const [id,field] of Object.entries({'search-input':'search','category-filter':'category','target-filter':'target','sentiment-filter':'sentiment','sentiment-source':'sentimentSource','outcome-filter':'outcome'}))$(id).addEventListener(id==='search-input'?'input':'change',e=>{state.filters[field]=e.target.value;state.page=0;render();});
$("paper-cases").onchange=e=>{state.filters.paper=e.target.checked;state.page=0;render();};
$("reset-filters").onclick=()=>{resetFilters();render();};
$("corrected-card").onclick=()=>{state.filters.outcome='corrected';state.page=0;syncFilterValues();render();};$("harmed-card").onclick=()=>{state.filters.outcome='harmed';state.page=0;syncFilterValues();render();};
$("prev-page").onclick=()=>{state.page--;renderTable();};$("next-page").onclick=()=>{state.page++;renderTable();};
$("close-detail").onclick=()=>{state.row=null;render();};
$("target-input").onchange=editTarget;
$("target-input").oninput=()=>{if($("target-input").value.trim()!==state.row?.target){$("run-button").disabled=true;$("save-target").hidden=true;$("teacher-prediction").textContent='—';$("tce-prediction").textContent='—';$("ground-truth").textContent='Unavailable';$("probability-bars").replaceChildren();$("analysis").hidden=true;$("prediction-refinement").hidden = true;$("prediction-status").textContent='Target changed';$("result-note").textContent='Confirm with Enter or leave the field to resolve the new target.';}};
$("target-input").onkeydown=e=>{if(e.key==='Enter')$("target-input").blur();};
$("run-button").onclick=()=>run([state.row]);$("batch-button").onclick=()=>run(batchRows());$("batch-scope").onchange=renderTable;$("stop-button").onclick=()=>{state.stop=true;renderBatch();};
$("create-aspect").onclick=createAspect;$("save-target").onclick=saveTarget;
$("export-csv").onclick=()=>download(`${state.scenario}-${state.view}-filtered.csv`,'\uFEFF'+A.csv(A.exportRows(filtered(),result)),'text/csv;charset=utf-8');
$("export-report").onclick=()=>download(`${state.scenario}-${state.view}-analysis.json`,JSON.stringify(report(),null,2),'application/json');
$("residual-slider").oninput=renderReplay;
$("sample-image").onerror=()=>{$("sample-image").hidden=true;$("image-note").textContent='Source image could not be loaded. No substitute image is used.';};
$("upload-input").onchange=async e=>{
 const domain=state.scenario;try{const file=e.target.files[0];if(!file)return;if(file.size>10*1024*1024)throw new Error('Maximum file size is 10 MB');const text=await file.text();let rows;try{rows=JSON.parse(text);}catch{rows=text.split(/\r?\n/).filter(x=>x.trim()).map(JSON.parse);}if(rows?.schema_version===1&&Array.isArray(rows.records))rows=rows.records;if(!Array.isArray(rows)||!rows.length||rows.length>10000)throw new Error('Expected 1–10,000 rows');
 const prefix=`import-${Date.now()}`;
 const normalized=rows.map((r,i)=>{if(typeof r?.text!=='string'||typeof r?.target!=='string')throw new Error(`Row ${i+1}: text and target must be strings`);const label=typeof r.label==='string'?labels.findIndex(x=>x.toLowerCase()===r.label.toLowerCase()):r.label;return {id:`${prefix}-${i}`,text:r.text,target:r.target,image:safeImage(r.image),category:String(r.category||'Imported'),label:A.validLabel(label)?label:null,source:`User file: ${file.name}`,group:typeof r.group==='string'?`${prefix}-${r.group}`:`${prefix}-${i}`,prepared:false,target_source:'User-provided target'};});
 datasets[domain]={name:file.name,source:null,note:'Imported records. Select Qwen raw image transfer for public HTTPS images. Reload to restore bundled data; export analyses to retain them.',records:normalized,aspect_records:[]};state.lastRun=null;switchScenario(domain);status(`Imported ${normalized.length} targets. Supplied prediction fields were ignored; labels are optional.`);
 }catch(error){status(`Import failed: ${error.message}`);}finally{e.target.value='';}
};
if(datasets.social.records.some(r=>r.dasco_history)){document.querySelector('option[value="dasco_live"]').disabled=false;state.provider='dasco_live';$("model-select").value=state.provider;}
if(Object.values(datasets).some(d=>[...d.records,...(d.aspect_records||[])].some(r=>r.qwen_raw_history)))document.querySelector('option[value="qwen_raw"]').disabled=false;
switchScenario('social');
if(location.protocol!=='file:')fetch('/api/health').then(r=>{if(!r.ok)throw new Error();return r.json();}).then(h=>{state.online=true;state.engine=h.feature_inference;state.dasco=!!h.dasco_inference;state.raw=!!h.full_image_inference;if(state.raw)document.querySelector('option[value="qwen_raw"]').disabled=false;if(state.dasco)document.querySelector('option[value="dasco_live"]').disabled=false;$("runtime-status").textContent=state.dasco&&state.raw?'GRC · DASCO + Qwen GPU connected':state.dasco?'GRC (DASCO) GPU connected':state.engine?'Feature engine connected':'Server connected · replay mode';render();}).catch(()=>{$("runtime-status").textContent='Historical replay · offline';});else $("runtime-status").textContent='Historical replay · offline';
