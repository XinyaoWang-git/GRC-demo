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
  for(let i=0;i<80;i++){if(await inspect("document.querySelector('#metric-total')?.textContent === '1,234'"))break;await delay(150);}
  assert.equal(await inspect("document.querySelector('#metric-predicted').textContent"),"1,234");
  await inspect("document.querySelector('[data-id=\"t17-5\"]').click()");
  assert.equal(await inspect("document.querySelector('#run-button').disabled"),true);
  for(const scenario of ['product','hotel']){
   await inspect(`document.querySelector('[data-scenario=${scenario}]').click();document.querySelector('.record-button').click()`);
   assert.equal(await inspect("document.querySelector('#metric-predicted').textContent"),"100");
   assert.equal(await inspect("document.querySelector('#run-button').disabled"),true);
   assert.equal(await inspect("document.querySelector('#prediction-status').textContent"),"Recorded image + text output");
  }
  assert.equal(await inspect("document.querySelector('#metric-accuracy').textContent"),"66.0%");
  await screenshot("offline-hotel.png");
  assert.equal(await inspect("document.documentElement.scrollWidth <= innerWidth"),true);
  await size(390,844);await delay(300);assert.equal(await inspect("document.documentElement.scrollWidth <= innerWidth"),true);await screenshot("mobile.png");
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({pass:true,errors,screenshots:6}));
}finally{if(socket)socket.close();chrome.kill();}
