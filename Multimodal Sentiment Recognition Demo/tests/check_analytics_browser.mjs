import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { setTimeout as delay } from "node:timers/promises";

const qa = process.argv[2];
const chrome = spawn("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", [
  "--headless=new", "--remote-debugging-port=0", "--no-first-run", "--no-default-browser-check",
  "--disable-background-networking", "--user-data-dir=" + join(qa, "profile"), "about:blank"
], { stdio: "ignore" });
let socket;
try {
  let port;
  for (let attempt = 0; attempt < 60 && !port; attempt++) {
    try {
      port = (await readFile(join(qa, "profile", "DevToolsActivePort"), "utf8")).split("\n")[0];
    } catch {
      await delay(100);
    }
  }
  assert.ok(port);
  const targets = await (await fetch("http://127.0.0.1:" + port + "/json/list")).json();
  socket = new WebSocket(targets.find(target => target.type === "page").webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, { once: true });
    socket.addEventListener("error", reject, { once: true });
  });

  const pending = new Map();
  const errors = [];
  let id = 0;
  socket.addEventListener("message", ({ data }) => {
    const reply = JSON.parse(data);
    if (reply.method === "Runtime.exceptionThrown") errors.push(reply.params.exceptionDetails.text);
    if (pending.has(reply.id)) {
      const { resolve, reject } = pending.get(reply.id);
      pending.delete(reply.id);
      if (reply.error) reject(reply.error);
      else resolve(reply.result);
    }
  });
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    id++;
    pending.set(id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params }));
  });
  const inspect = async expression => {
    const result = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
    assert.equal(result.exceptionDetails, undefined, JSON.stringify(result.exceptionDetails));
    return result.result.value;
  };
  const size = (width, height) => send("Emulation.setDeviceMetricsOverride", {
    width, height, deviceScaleFactor: 1, mobile: false
  });
  const screenshot = async file => {
    const { data } = await send("Page.captureScreenshot", { format: "png" });
    await writeFile(join(qa, file), Buffer.from(data, "base64"));
  };

  await send("Runtime.enable");
  await size(1440, 1080);
  const url = process.argv[3] || pathToFileURL(resolve("index.html")).href;
  await send("Page.navigate", { url });

  for(let i=0;i<300;i++){if(await inspect("document.querySelector('#metric-total')?.textContent === '1,234'"))break;await delay(100);}
  assert.equal(await inspect("document.querySelector('#metric-total').textContent"),'1,234');
  assert.equal(await inspect("document.querySelectorAll('.record-button').length"),100);
  await inspect("document.querySelector('#search-input').value='vogue';document.querySelector('#search-input').dispatchEvent(new Event('input'))");
  const expected=await inspect("datasets.social.records.filter(r=>(r.id+' '+r.target+' '+r.text+' '+r.category).toLowerCase().includes('vogue')).length");
  assert.equal(await inspect("Number(document.querySelector('#metric-total').textContent)"),expected);
  assert.equal(await inspect("document.querySelectorAll('.record-button').length"),expected);
  assert.equal(await inspect("report().summary.total"),expected);
  await inspect("document.querySelector('#reset-filters').click();document.querySelector('#next-page').click()");
  assert.equal(await inspect("document.querySelector('#metric-total').textContent"),'1,234');
  assert.ok((await inspect("document.querySelector('#page-label').textContent")).startsWith('101'));
  await inspect("document.querySelector('[data-scenario=hotel]').click();document.querySelector('#category-filter').value='AMENITY';document.querySelector('#category-filter').dispatchEvent(new Event('change'))");
  assert.equal(await inspect("document.querySelector('#metric-total').textContent"),'32');
  await inspect("document.querySelector('#reset-filters').click();document.querySelector('#harmed-card').click()");
  assert.equal(await inspect("document.querySelector('#metric-total').textContent"),'13');
  assert.equal(await inspect("document.querySelector('#metric-accuracy').textContent"),'0.0%');
  await inspect("document.querySelector('#reset-filters').click();document.querySelector('#transition-matrix button[data-transition=\"0-1\"]').click()");
  assert.equal(await inspect("report().summary.total"),await inspect("datasets.hotel.records.filter(r=>argmax(r.qwen_raw_history.teacher)===0&&argmax(r.qwen_raw_history.student)===1).length"));
  await screenshot('hotel-filter.png');
  await inspect("document.querySelector('[data-scenario=product]').click();document.querySelector('#analysis-view').value='aspects';document.querySelector('#analysis-view').dispatchEvent(new Event('change'))");
  assert.equal(await inspect("document.querySelector('#metric-total').textContent"),'349');
  assert.equal(await inspect("document.querySelector('#metric-predicted').textContent"),'349');
  assert.equal(await inspect("document.querySelector('#metric-accuracy').textContent"),'—');assert.equal(await inspect("document.querySelector('#confusion-matrix').hidden"),true);
  assert.equal(await inspect("document.querySelectorAll('#aspect-summary tbody tr').length"),8);
  await inspect("document.querySelector('#category-filter').value='Packaging';document.querySelector('#category-filter').dispatchEvent(new Event('change'))");
  assert.equal(await inspect("document.querySelector('#metric-total').textContent"),'41');
  assert.equal(await inspect("report().records.every(r=>r.target==='packaging'&&r.label===null)"),true);
  await screenshot('product-packaging.png');
  await inspect("download=(name,content,type)=>{window.exported={name,content,type}};document.querySelector('#export-report').click()");
  assert.equal(await inspect("JSON.parse(window.exported.content).scope.filtered_targets"),41);
  assert.equal(await inspect("JSON.parse(window.exported.content).summary.student.accuracy"),null);
  await inspect("document.querySelector('#export-csv').click()");
  assert.ok((await inspect("window.exported.content")).includes('target_source'));
  await inspect("document.querySelector('#new-aspect').value='cap';document.querySelector('#new-aspect-category').value='Packaging';document.querySelector('#create-aspect').click()");
  assert.equal(await inspect("report().scope.distinct_reviews"),41);
  assert.equal(await inspect("report().summary.predicted"),0);
  assert.equal(await inspect("report().records.every(r=>r.label===null&&!r.qwen_raw_history)"),true);
  assert.equal(await inspect("datasets.product.aspect_records.filter(r=>r.target==='packaging').length"),41);
  // Local UI fixture only: test cancellation, failures and stable queues; never written to delivered data.
  await inspect(`state.raw=true;state.online=true;const transfer=new DataTransfer();transfer.items.add(new File([JSON.stringify(Array.from({length:7},(_,i)=>({text:'sample '+i,target:'packaging',image:'https://example.org/test.jpg'})))],'test.json',{type:'application/json'}));document.querySelector('#upload-input').files=transfer.files;document.querySelector('#upload-input').dispatchEvent(new Event('change'));`);
  for(let i=0;i<100;i++){if(await inspect("document.querySelector('#metric-total').textContent==='7'"))break;await delay(50);}
  await inspect(`window.fixtureCalls=[];window.fixtureFail=false;window.fetch=async(url,opts)=>{const body=JSON.parse(opts.body);window.fixtureCalls.push(body);await new Promise(r=>setTimeout(r,200));return {ok:true,json:async()=>({elapsed_ms:100,results:body.records.map((r,i)=>window.fixtureFail&&i===0?{id:r.id,result:null,error:'fixture failure'}:{id:r.id,result:{teacher:[0,1,0],student:[1,0,0],utility:[.2,.2,.6],utility_labels:['Trust','Uncertain','Repair'],confidence:.5,gate:.3,raw_residual:[1,-1,0],applied_residual:[1,-1,0],source:'UI test fixture',mode:'live_raw_qwen',internals_source:'UI fixture',utility_note:'fixture'}})})};};document.querySelector('#outcome-filter').value='unpredicted';document.querySelector('#outcome-filter').dispatchEvent(new Event('change'));document.querySelector('#batch-scope').value='filtered';document.querySelector('#batch-scope').dispatchEvent(new Event('change'));document.querySelector('#batch-button').click();document.querySelector('#stop-button').click();`);
  for(let i=0;i<100;i++){if(await inspect("!state.busy"))break;await delay(50);}
  assert.equal(await inspect("state.lastRun.queued"),7);assert.equal(await inspect("state.lastRun.processed"),4);assert.equal(await inspect("state.lastRun.status"),'Stopped');assert.equal(await inspect("report().summary.total"),3);
  await inspect("window.fixtureFail=true;document.querySelector('#batch-button').click()");
  for(let i=0;i<100;i++){if(await inspect("!state.busy"))break;await delay(50);}
  assert.equal(await inspect("state.lastRun.errors.length"),1);assert.equal(await inspect("state.lastRun.success"),2);assert.equal(await inspect("state.lastRun.status"),'Completed with errors');assert.equal(await inspect("document.querySelector('#batch-errors').hidden"),false);
  await inspect("document.querySelector('#reset-filters').click()");assert.equal(await inspect("report().summary.predicted"),6);assert.equal(await inspect("report().summary.student.accuracy"),null);
  assert.equal(await inspect("document.documentElement.scrollWidth <= innerWidth"),true);
  await size(390,844);await delay(200);assert.equal(await inspect("document.documentElement.scrollWidth <= innerWidth"),true);await screenshot('mobile.png');
  assert.deepEqual(errors,[]);console.log(JSON.stringify({pass:true,checks:['linked filters','pagination scope','labelled corrections','transition drilldown','349 actual aspects','export scope','new targets clear labels','fixed batch queue','cancel','failure handling','mobile'],errors}));
}finally{if(socket)socket.close();chrome.kill();}
