/* Shared, pure statistics used by filters, charts and exports. */
(function(root){
 "use strict";
 const labels=["Positive","Neutral","Negative"];
 const validLabel=x=>Number.isInteger(x)&&x>=0&&x<3;
 const argmax=x=>x.indexOf(Math.max(...x));
 const vector=x=>Array.isArray(x)&&x.length===3&&x.every(Number.isFinite);
 const paired=r=>!!r&&vector(r.teacher)&&vector(r.student);
 const category=r=>r.category||"Unspecified";
 const normalize=x=>String(x??"").trim().toLowerCase();
 const reviewKey=r=>r.group||r.parent_id||r.id;
 function outcome(row,result){
  if(!paired(result))return "unpredicted";
  if(!validLabel(row.label))return "unlabelled";
  const t=argmax(result.teacher)===row.label,s=argmax(result.student)===row.label;
  return t?(s?"stable_correct":"harmed"):(s?"corrected":"stable_wrong");
 }
 function filter(rows,filters,getResult){
  return rows.filter(row=>{
   const r=getResult(row),has=paired(r),o=outcome(row,r);
   if(filters.paper&&!row.history)return false;
   if(filters.search&&!normalize([row.id,row.parent_id,row.target,row.text,row.category].join(" ")).includes(normalize(filters.search)))return false;
   if(filters.category&&category(row)!==filters.category)return false;
   if(filters.target&&normalize(row.target)!==normalize(filters.target))return false;
   if(filters.sentiment!==""&&filters.sentiment!=null){
    const v=filters.sentimentSource==="labels"?row.label:has?argmax(r[filters.sentimentSource||"student"]):null;
    if(v!==Number(filters.sentiment))return false;
   }
   if(filters.outcome&&filters.outcome!=="all"){
    if(filters.outcome==="changed"||filters.outcome==="unchanged"){
     if(!has||(argmax(r.teacher)!==argmax(r.student))!==(filters.outcome==="changed"))return false;
    }else if(o!==filters.outcome)return false;
   }
   if(filters.transition&&(!has||`${argmax(r.teacher)}-${argmax(r.student)}`!==filters.transition))return false;
   return true;
  });
 }
 function metric(rows,getResult,field){
  const cm=Array.from({length:3},()=>[0,0,0]);let n=0;
  for(const row of rows){const r=getResult(row);if(!validLabel(row.label)||!paired(r))continue;cm[row.label][argmax(r[field])]++;n++;}
  const correct=cm.reduce((s,r,i)=>s+r[i],0);
  const f1=cm.map((r,i)=>{const denominator=r.reduce((a,b)=>a+b,0)+cm.reduce((s,row)=>s+row[i],0);return denominator?2*r[i]/denominator:0;});
  return {n,correct,accuracy:n?correct/n:null,macro_f1:n?f1.reduce((a,b)=>a+b,0)/3:null,confusion:cm};
 }
 function distribution(rows,getResult,field){
  const counts=[0,0,0];let n=0;
  for(const row of rows){const r=getResult(row);const v=field==="labels"?row.label:paired(r)?argmax(r[field]):null;if(validLabel(v)){counts[v]++;n++;}}
  return {counts,n};
 }
 function summarize(rows,getResult){
  const transitions=Array.from({length:3},()=>[0,0,0]);let predicted=0,changed=0,corrected=0,harmed=0,stable_correct=0,stable_wrong=0;const timings=[];const modes={};
  for(const row of rows){const r=getResult(row);if(!paired(r))continue;predicted++;const t=argmax(r.teacher),s=argmax(r.student);transitions[t][s]++;changed+=Number(t!==s);
   const o=outcome(row,r);corrected+=Number(o==="corrected");harmed+=Number(o==="harmed");stable_correct+=Number(o==="stable_correct");stable_wrong+=Number(o==="stable_wrong");
   if(Number.isFinite(r.forward_ms)&&r.forward_ms>=0)timings.push(r.forward_ms);
   modes[r.mode||"unspecified"]=(modes[r.mode||"unspecified"]||0)+1;
  }
  const teacher=metric(rows,getResult,"teacher"),student=metric(rows,getResult,"student");
  return {total:rows.length,reviews:new Set(rows.map(reviewKey)).size,predicted,missing:rows.length-predicted,coverage:rows.length?predicted/rows.length:null,changed,unchanged:predicted-changed,corrected:student.n?corrected:null,harmed:student.n?harmed:null,stable_correct:student.n?stable_correct:null,stable_wrong:student.n?stable_wrong:null,teacher,student,delta_accuracy:student.n?student.accuracy-teacher.accuracy:null,transitions,distributions:{labels:distribution(rows,getResult,"labels"),teacher:distribution(rows,getResult,"teacher"),student:distribution(rows,getResult,"student")},timing:{n:timings.length,mean_ms:timings.length?timings.reduce((a,b)=>a+b,0)/timings.length:null},modes};
 }
 function groups(rows,getResult,field="target"){
  const map=new Map();for(const row of rows){const name=field==="category"?category(row):row.target||"Unspecified",key=field==="target"?normalize(name):name;if(!map.has(key))map.set(key,{name,items:[]});map.get(key).items.push(row);}
  return [...map.values()].map(({name,items})=>({name,...summarize(items,getResult)})).sort((a,b)=>b.total-a.total||a.name.localeCompare(b.name));
 }
 function probabilities(x){const m=Math.max(...x),v=x.map(n=>Math.exp(n-m)),s=v.reduce((a,b)=>a+b,0);return v.map(n=>n/s);}
 function exportRows(rows,getResult){return rows.map(row=>{
  const r=getResult(row),has=paired(r),teacher=has?probabilities(r.teacher):[],student=has?probabilities(r.student):[];
  const entry={id:row.id,parent_id:row.parent_id||"",target:row.target,category:category(row),text:row.text,image:row.image||"",target_source:row.target_source||"dataset",label:validLabel(row.label)?labels[row.label]:null,teacher:has?labels[argmax(r.teacher)]:null,student:has?labels[argmax(r.student)]:null,outcome:outcome(row,r),changed:has?argmax(r.teacher)!==argmax(r.student):null,gate:has?r.gate:null,mode:has?r.mode:null,forward_ms:has&&Number.isFinite(r.forward_ms)?r.forward_ms:null};
  labels.forEach((l,i)=>{entry['teacher_'+l.toLowerCase()]=has?teacher[i]:null;entry['student_'+l.toLowerCase()]=has?student[i]:null;});return entry;
 });}
 function csv(rows){if(!rows.length)return "";const keys=Object.keys(rows[0]);const cell=value=>{let s=value==null?"":String(value);if(/^[=+@\-\t\r]/.test(s))s="'"+s;return '"'+s.replace(/"/g,'""')+'"';};return [keys.map(cell).join(','),...rows.map(r=>keys.map(k=>cell(r[k])).join(','))].join('\r\n');}
 const api={labels,validLabel,argmax,paired,category,normalize,reviewKey,outcome,filter,metric,distribution,summarize,groups,probabilities,exportRows,csv};
 if(typeof module!=="undefined"&&module.exports)module.exports=api;else root.Analytics=api;
})(typeof window!=="undefined"?window:globalThis);
