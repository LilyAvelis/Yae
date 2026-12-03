// Run with Node 22+ on Windows. Set CHROMIUM_EXE to select another Chromium build.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { once } from "node:events";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const output = path.resolve(here, "../../target/galagern-html/js");
const executable = process.env.CHROMIUM_EXE || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const warmup = 2, motionRuns = 6, domRuns = 48;

// Chromium's debugging pipe uses NUL-delimited JSON on descriptors 3 and 4.
function connect(child) {
  let serial = 0, pendingBytes = Buffer.alloc(0);
  const pending = new Map(), httpResponses = [];
  function fail(error) {
    for (const { reject } of pending.values()) reject(error);
    pending.clear();
  }
  child.once("error", fail);
  child.once("exit", code => fail(new Error("Chromium exited with code " + code)));
  child.stdio[3].on("error", fail);
  child.stdio[4].on("error", fail);
  child.stdio[4].on("data", bytes => {
    pendingBytes = Buffer.concat([pendingBytes, bytes]);
    let end;
    while ((end = pendingBytes.indexOf(0)) >= 0) {
      const message = JSON.parse(pendingBytes.toString("utf8", 0, end));
      pendingBytes = pendingBytes.subarray(end + 1);
      if (message.method === "Network.responseReceived" && /^https?:/.test(message.params.response.url)) {
        httpResponses.push(message.params.response.url);
      }
      const call = pending.get(message.id);
      if (!call) continue;
      pending.delete(message.id);
      if (message.error) call.reject(new Error(JSON.stringify(message.error)));
      else call.resolve(message.result);
    }
  });
  function send(method, params = {}, sessionId) {
    const id = ++serial;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        pending.delete(id);
        reject(new Error("Timed out calling " + method));
      }, 20_000);
      pending.set(id, {
        resolve: value => { clearTimeout(timer); resolve(value); },
        reject: error => { clearTimeout(timer); reject(error); },
      });
      child.stdio[3].write(JSON.stringify({ id, method, params, sessionId }) + "\0");
    });
  }
  return { send, httpResponses };
}

function distribution(values, boundary) {
  const sorted = [...values].sort((a, b) => a - b);
  assert.ok(sorted.length && sorted.every(Number.isFinite));
  const percentile = q => +sorted[Math.ceil(q * sorted.length) - 1].toFixed(3);
  return { boundary, samples: sorted.length, p50_ms: percentile(0.5), p95_ms: percentile(0.95),
    raw_ms: values.map(n => +n.toFixed(3)) };
}

// The following functions run inside the unmodified local fixture.
async function motionExact() {
  const card = document.querySelector("#motion-card");
  const stage = card.parentElement.getBoundingClientRect();
  const initialLeft = card.getBoundingClientRect().left;
  document.querySelector("#play").click();
  const [animation] = card.getAnimations();
  animation.pause();
  await animation.ready;
  const samples = [0, 200, 400].map(t => {
    animation.currentTime = t;
    const style = getComputedStyle(card);
    const box = card.getBoundingClientRect();
    return { tick_ms: animation.currentTime, translate_x_px: new DOMMatrixReadOnly(style.transform).m41,
      opacity: Number(style.opacity), left_px: box.left, delta_left_px: box.left - initialLeft,
      visible_width_px: Math.min(stage.right, box.right) - Math.max(stage.left, box.left) };
  });
  animation.cancel();
  return samples;
}

async function motionTiming(warmups, runs) {
  const frames = [], first = [];
  const card = document.querySelector("#motion-card"), button = document.querySelector("#play");
  for (let run = -warmups; run < runs; run++) {
    const start = performance.now();
    button.click();
    const [animation] = card.getAnimations();
    let previous;
    for (;;) {
      const t = await new Promise(resolve => requestAnimationFrame(resolve));
      const finished = animation.playState === "finished";
      const opacity = +getComputedStyle(card).opacity;
      if (finished && opacity !== 0.5) throw Error("Unexpected terminal opacity");
      if (run >= 0) {
        if (previous === undefined) first.push(performance.now() - start);
        else frames.push(t - previous);
      }
      previous = t;
      if (finished) break;
    }
    animation.cancel();
  }
  return { frames, first };
}

async function domTiming(warmups, runs) {
  const details = document.querySelector("#details"), text = document.querySelector("#details-text");
  const next = document.querySelector("#next-block"), button = document.querySelector("#expand");
  const oldText = text.textContent, oldClass = details.className;
  function snapshot() {
    const box = details.getBoundingClientRect();
    return { width_px: box.width, height_px: box.height, next_top_px: next.getBoundingClientRect().top,
      text: text.textContent, expanded: details.classList.contains("expanded") };
  }
  const before = snapshot(), elapsed = [];
  let immediate, after;
  for (let run = -warmups; run < runs; run++) {
    details.className = oldClass;
    details.style.removeProperty("width");
    text.textContent = oldText;
    if (next.getBoundingClientRect().top !== before.next_top_px) throw Error("Layout reset failed");
    const start = performance.now();
    button.click();
    if (run === -warmups) immediate = snapshot();
    // The fixture registered its callback in click(), before this observer.
    await new Promise(resolve => requestAnimationFrame(resolve));
    const top = next.getBoundingClientRect().top;
    const stop = performance.now();
    if (top <= before.next_top_px) throw Error("Sibling did not move");
    if (run >= 0) elapsed.push(stop - start);
    after = snapshot();
  }
  return { before, immediate, after, delta_top_px: after.next_top_px - before.next_top_px, elapsed };
}

await mkdir(output, { recursive: true });
const profile = await mkdtemp(path.join(output, "chromium-profile-"));
const args = [
  "--headless=new", "--remote-debugging-pipe", "--user-data-dir=" + profile, "--no-first-run",
  "--no-default-browser-check", "--disable-background-networking", "--disable-component-update",
  "--disable-sync", "--disable-extensions", "--disable-default-apps", "--disable-domain-reliability",
  "--disable-breakpad", "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
  "--disable-features=OptimizationHints,MediaRouter,msEdgeSync,msEdgeShoppingAssistant",
  "--host-resolver-rules=MAP * ~NOTFOUND", "--proxy-server=127.0.0.1:9", "about:blank",
];
const child = spawn(executable, args, { windowsHide: true, stdio: ["ignore", "ignore", "ignore", "pipe", "pipe"] });
const closed = once(child, "close").catch(() => undefined);
const cdp = connect(child);
try {
  const browser = await cdp.send("Browser.getVersion");
  const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
  const send = (method, params) => cdp.send(method, params, sessionId);
  await send("Page.enable");
  await send("Network.enable");
  await send("Network.setBlockedURLs", { urls: ["http://*", "https://*", "ws://*", "wss://*"] });
  await send("Emulation.setDeviceMetricsOverride", { width: 1200, height: 820, deviceScaleFactor: 1, mobile: false });
  await send("Page.bringToFront");
  async function evaluate(expression) {
    const { result, exceptionDetails } = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (exceptionDetails) throw Error(exceptionDetails.exception?.description || exceptionDetails.text);
    return result.value;
  }
  async function load(name) {
    const file = path.join(here, "fixtures", name);
    const url = pathToFileURL(file).href;
    const nav = await send("Page.navigate", { url });
    assert.ok(!nav.errorText, nav.errorText);
    for (let attempt = 0; attempt < 100; attempt++) {
      if (await evaluate("location.href === " + JSON.stringify(url) + " && document.readyState === 'complete'")) {
        await evaluate("document.fonts.ready.then(() => true)");
        return createHash("sha256").update(await readFile(file)).digest("hex");
      }
      await new Promise(resolve => setTimeout(resolve, 20));
    }
    throw Error("Local page did not finish loading " + name);
  }
  const motionHash = await load("js-motion.html");
  const exact = await evaluate("(" + motionExact + ")()");
  assert.deepEqual(exact.map(s => [s.tick_ms, s.translate_x_px, s.opacity, s.delta_left_px]),
    [[0, 0, 1, 0], [200, 48, 0.75, 48], [400, 96, 0.5, 96]]);
  const timeline = await evaluate("(" + motionTiming + ")(" + warmup + "," + motionRuns + ")");
  const domHash = await load("js-dom.html");
  const { elapsed, ...dom } = await evaluate("(" + domTiming + ")(" + warmup + "," + domRuns + ")");
  assert.deepEqual(dom.before, dom.immediate);
  assert.equal(dom.after.expanded, true);
  assert.equal(dom.after.width_px, 190);
  assert.notEqual(dom.before.text, dom.after.text);
  assert.equal(dom.delta_top_px, dom.after.height_px - dom.before.height_px);
  assert.deepEqual(cdp.httpResponses, []);
  const report = { utc: new Date().toISOString(), browser, viewport_css_px: [1200, 820], device_scale: 1,
    http_responses: cdp.httpResponses, fixture_sha256: { "js-motion.html": motionHash, "js-dom.html": domHash },
    warmup_runs_per_fixture: warmup, motion_runs: motionRuns, dom_runs: domRuns,
    clock_notes: "Nearest-rank percentiles. Browser document clock, headless. No scanout, GPU timestamp or end-to-end present measurement. Excludes navigation and DevTools transport.",
    motion: { exact, raf_interval: distribution(timeline.frames, "Difference of successive requestAnimationFrame callback timestamps within a running animation, through the callback observing finished."),
      click_to_first_raf: distribution(timeline.first, "performance.now immediately before button.click to after reading playState and computed opacity in the first rAF microtask.") },
    dom: { ...dom, click_to_layout_read: distribution(elapsed, "performance.now immediately before button.click to after reading next-block.getBoundingClientRect().top in the first rAF observer microtask after the fixture's mutation callback.") } };
  const reportPath = path.join(output, "chromium-reference.json");
  await writeFile(reportPath, JSON.stringify(report, null, 2) + "\n");
  console.log(reportPath);
} finally {
  if (child.exitCode === null && child.pid) {
    try { await cdp.send("Browser.close"); } catch { child.kill(); }
  }
  await closed;
  if (path.dirname(profile) === output && path.basename(profile).startsWith("chromium-profile-")) {
    await rm(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  }
}
