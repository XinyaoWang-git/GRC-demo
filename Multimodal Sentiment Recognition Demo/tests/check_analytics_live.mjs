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

  const waitFor=async(expr,tries=900)=>{for(let i=0;i<tries;i++){if(await inspect(expr))return;await delay(100);}throw new Error('Timeout: '+expr);};
  await waitFor("document.querySelector('#runtime-status')?.textContent.includes('DASCO + Qwen GPU connected')");
  // Actual frozen-feature batch across the entire filter, preserving the full denominator.
  await inspect("document.querySelector('#model-select').value='qwen';document.querySelector('#model-select').dispatchEvent(new Event('change'));document.querySelector('#search-input').value='vogue';document.querySelector('#search-input').dispatchEvent(new Event('input'));document.querySelector('#batch-scope').value='filtered';document.querySelector('#batch-scope').dispatchEvent(new Event('change'));document.querySelector('#batch-button').click()");
  await waitFor("!state.busy");assert.equal(await inspect("state.lastRun.status"),'Completed');assert.equal(await inspect("state.lastRun.success===report().scope.filtered_targets"),true);
  // Actual DASCO new target, retained in the aspect workspace and rerunnable there.
  await inspect("document.querySelector('[data-scenario=social]').click();document.querySelector('[data-id=\"t17-5\"]').click()");
  await waitFor("scopedTargets.has('t17-5')");
  await inspect("document.querySelector('#target-input').value='cover';document.querySelector('#target-input').dispatchEvent(new Event('change'));document.querySelector('#run-button').click()");
  await waitFor("!state.busy");assert.equal(await inspect("document.querySelector('#prediction-status').textContent"),'Live DASCO output');
  await inspect("document.querySelector('#save-target').click();document.querySelector('#close-detail').click();document.querySelector('#analysis-view').value='aspects';document.querySelector('#analysis-view').dispatchEvent(new Event('change'))");
  assert.equal(await inspect("report().summary.predicted"),1);assert.equal(await inspect("report().summary.student.n"),0);assert.equal(await inspect("state.provider"),'dasco_live');
  await inspect("document.querySelector('#batch-button').click()");await waitFor("!state.busy");assert.equal(await inspect("state.lastRun.success"),1);
  // Actual raw image inference for a user-created aspect; no labels or scores copied.
  await inspect("document.querySelector('[data-scenario=product]').click();document.querySelector('#search-input').value='amazon-5';document.querySelector('#search-input').dispatchEvent(new Event('input'));document.querySelector('#new-aspect').value='polish application';document.querySelector('#new-aspect-category').value='Application';document.querySelector('#create-aspect').click()");
  assert.equal(await inspect("report().summary.predicted"),0);assert.equal(await inspect("report().summary.student.n"),0);
  await inspect("document.querySelector('#batch-scope').value='missing';document.querySelector('#batch-scope').dispatchEvent(new Event('change'));document.querySelector('#batch-button').click()");await waitFor("!state.busy");
  assert.equal(await inspect("state.lastRun.status"),'Completed');assert.ok(await inspect("state.lastRun.success>0"));assert.equal(await inspect("report().records.every(r=>r.prediction.mode==='live_raw_qwen'&&r.label===null)"),true);
  await inspect("document.querySelector('.record-button').click();document.querySelector('#analysis').open=true");await screenshot('new-aspect-live.png');
  assert.equal(await inspect("document.querySelector('#ground-truth').textContent"),'Unavailable');
  await inspect("document.querySelector('#close-detail').click();document.querySelector('#reset-filters').click();document.querySelector('#category-filter').value='Packaging';document.querySelector('#category-filter').dispatchEvent(new Event('change'))");
  await screenshot('analytics-live.png');
  await inspect("document.querySelector('.analytics-wide').scrollIntoView()");await screenshot('matrices-live.png');
  assert.equal(await inspect("document.documentElement.scrollWidth<=innerWidth"),true);assert.deepEqual(errors,[]);
  console.log(JSON.stringify({pass:true,tests:['GPU filtered batch','DASCO saved target rerun','new Qwen aspect to analytics','labels cleared','live charts'],errors}));
}finally{if(socket)socket.close();chrome.kill();}
