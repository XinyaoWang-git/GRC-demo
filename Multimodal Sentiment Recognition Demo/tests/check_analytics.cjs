const assert=require('node:assert/strict');
const A=require('../analytics.js');
const v=i=>[0,1,2].map(j=>i===j?3:-1);
const rows=[
 {id:'fix',group:'review1',target:'packaging',category:'Packaging',label:0,text:'broken box',image:'x'},
 {id:'harm',group:'review1',target:'scent',category:'Scent',label:2,text:'strong scent'},
 {id:'correct',group:'review2',target:'packaging',category:'Packaging',label:1,text:'box'},
 {id:'wrong',group:'review3',target:'texture',category:'Texture',label:0,text:'smooth'},
 {id:'unknown',group:'review4',target:'packaging',category:'Packaging',label:null,text:'box'},
 {id:'pending',group:'review5',target:'packaging',category:'Packaging',label:2,text:'box'},
 {id:'badlabel',group:'review6',target:'scent',category:'Scent',label:9,text:'perfume'},
];
const results={fix:{teacher:v(1),student:v(0)},harm:{teacher:v(2),student:v(0)},correct:{teacher:v(1),student:v(1)},wrong:{teacher:v(2),student:v(1)},unknown:{teacher:v(0),student:v(2)},badlabel:{teacher:v(0),student:v(0)}};
const get=r=>results[r.id];
const s=A.summarize(rows,get);assert.equal(s.total,7);assert.equal(s.reviews,6);assert.equal(s.predicted,6);assert.equal(s.missing,1);assert.equal(s.changed,4);assert.equal(s.student.n,4);assert.equal(s.teacher.accuracy,.5);assert.equal(s.student.accuracy,.5);assert.equal(s.corrected,1);assert.equal(s.harmed,1);assert.equal(s.stable_wrong,1);assert.equal(s.stable_correct,1);assert.ok(Math.abs(s.student.macro_f1-7/18)<1e-12);assert.equal(s.distributions.labels.n,5);assert.equal(s.transitions.flat().reduce((a,b)=>a+b,0),6);
const f={search:'box',category:'Packaging',target:'packaging',sentiment:'',outcome:'all'};const sub=A.filter(rows,f,get);assert.deepEqual(sub.map(r=>r.id),['fix','correct','unknown','pending']);assert.equal(A.summarize(sub,get).corrected,1);assert.equal(A.summarize(sub,get).student.n,2);
assert.deepEqual(A.filter(rows,{outcome:'harmed'},get).map(r=>r.id),['harm']);assert.deepEqual(A.filter(rows,{transition:'1-0'},get).map(r=>r.id),['fix']);assert.deepEqual(A.filter(rows,{sentimentSource:'labels',sentiment:'2'},get).map(r=>r.id),['harm','pending']);assert.deepEqual(A.filter(rows,{outcome:'unpredicted'},get).map(r=>r.id),['pending']);assert.equal(A.summarize([],get).student.accuracy,null);assert.equal(A.summarize([rows[4]],get).harmed,null);assert.equal(A.summarize([rows[4]],get).changed,1);
const exported=A.exportRows(rows,get);assert.equal(exported[4].label,null);assert.equal(exported[5].teacher,null);assert.equal(exported[0].outcome,'corrected');assert.ok(Math.abs(exported[0].student_positive+exported[0].student_neutral+exported[0].student_negative-1)<1e-10);assert.ok(A.csv([{text:'=WEBSERVICE("x")',target:'a,b\n"c"'}]).includes("'=WEBSERVICE"));
assert.equal(A.groups([{...rows[0],target:'Packaging'},{...rows[2],target:'packaging'}],get).length,1);
const fs=require('node:fs'),path=require('node:path'),d=JSON.parse(fs.readFileSync(path.join(__dirname,'../data/datasets.json')));
const h=A.summarize(d.hotel.records,r=>r.qwen_raw_history);assert.equal(h.teacher.accuracy,.78);assert.equal(h.student.accuracy,.66);assert.equal(h.corrected,1);assert.equal(h.harmed,13);
const t=A.summarize(d.social.records,r=>r.dasco_history);assert.equal(t.total,1234);assert.equal(t.corrected,12);assert.equal(t.harmed,9);
const p=A.summarize(d.product.records,r=>r.qwen_raw_history);assert.equal(p.student.accuracy,null);assert.equal(p.changed,27);
// Pagination never participates in aggregate selection.
assert.equal(A.filter(d.social.records,{},r=>r.dasco_history).length,1234);
console.log('PASS: exact confusion/F1/correction counts, filter intersection, unlabeled/missing outputs, CSV escaping, verified dataset totals');
