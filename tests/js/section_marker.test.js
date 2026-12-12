// Drives components/section_marker/index.html in jsdom next to a fake Streamlit page with
// three videos, and checks what it sends back. Run: node tests/js/section_marker.test.js
// (needs jsdom: npm install jsdom). Exits non-zero on the first failed check.
const assert = require("assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { JSDOM, VirtualConsole } = require("jsdom");

const marker = path.resolve(__dirname, "../../components/section_marker/index.html");
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "marker-"));
fs.copyFileSync(marker, path.join(dir, "marker.html"));
fs.writeFileSync(path.join(dir, "parent.html"),
  '<html><body><div><video id="other"></video></div><div id="block"><video id="mine"></video>' +
  '<iframe id="f" src="marker.html"></iframe></div><video id="after"></video></body></html>');

const errors = [];
const vc = new VirtualConsole();
vc.on("jsdomError", e => errors.push(e.message));
const sleep = ms => new Promise(r => setTimeout(r, ms));

JSDOM.fromFile(path.join(dir, "parent.html"),
  { runScripts: "dangerously", resources: "usable", virtualConsole: vc }).then(dom => {
  const w = dom.window, doc = w.document;
  const v = doc.getElementById("mine");
  let t = 0, paused = true;
  Object.defineProperty(v, "currentTime", { get: () => t, set: x => { t = x; v.dispatchEvent(new w.Event("seeked")); } });
  Object.defineProperty(v, "duration", { get: () => 120 });
  Object.defineProperty(v, "paused", { get: () => paused });
  v.play = () => { paused = false; v.dispatchEvent(new w.Event("play")); return Promise.resolve(); };
  v.pause = () => { paused = true; v.dispatchEvent(new w.Event("pause")); };
  const msgs = [];
  w.addEventListener("message", e => msgs.push(e.data));
  const sent = () => msgs.filter(m => m.type === "streamlit:setComponentValue").map(m => m.value);
  const f = doc.getElementById("f");
  f.addEventListener("load", async () => {
    try {
      const cw = f.contentWindow, cd = cw.document;
      await sleep(50);
      cw.postMessage({ type: "streamlit:render", args: { sections: [{ start: 1, end: 3 }], duration: 120 } }, "*");
      await sleep(50);
      assert.ok(msgs.some(m => m.type === "streamlit:componentReady" && m.apiVersion === 1), "says it is ready");
      assert.strictEqual(cw.__alignnerMarker.findVideo().id, "mine", "uses the video right above it");
      assert.strictEqual(cd.querySelectorAll("#lane .sec").length, 1, "shows the saved section");

      // Mark while playing: press once to start, M on the page to end.
      t = 10; cd.getElementById("rec").click(); await sleep(10);
      assert.ok(!paused, "keeps playing while marking");
      t = 18.4; v.dispatchEvent(new w.Event("timeupdate"));
      doc.dispatchEvent(new w.KeyboardEvent("keydown", { key: "m", bubbles: true })); await sleep(10);
      let s = sent();
      assert.deepStrictEqual([s[0].action, s[0].start, s[0].end], ["add", 10, 18.4]);

      // Start here / End here.
      v.pause(); t = 30; cd.getElementById("start").click(); t = 35.5; cd.getElementById("end").click(); await sleep(10);
      s = sent();
      assert.deepStrictEqual([s[1].action, s[1].start, s[1].end], ["add", 30, 35.5]);

      // Too short: nothing sent, a message instead.
      t = 40; cd.getElementById("start").click(); t = 40.1; cd.getElementById("end").click(); await sleep(10);
      assert.strictEqual(sent().length, 2, "too-short section not sent");
      assert.ok(cd.getElementById("msg").textContent.length > 0, "explains why");

      // This frame → look at it below.
      t = 33; cd.getElementById("frame").click(); await sleep(10);
      s = sent();
      assert.deepStrictEqual([s[2].action, s[2].t], ["frame", 33]);
      assert.strictEqual(new Set(s.map(x => x.id)).size, s.length, "every event has its own id");

      // M typed into a text box is just typing.
      const inp = doc.createElement("input"); doc.body.appendChild(inp); v.play();
      const before = cw.__alignnerMarker.state().pending;
      inp.dispatchEvent(new w.KeyboardEvent("keydown", { key: "m", bubbles: true })); await sleep(10);
      assert.strictEqual(cw.__alignnerMarker.state().pending, before, "typing m doesn't mark");

      // ▶ on a section plays it and stops at its end.
      v.pause(); cd.querySelector(".chip button").click();
      assert.ok(t === 1 && !paused, "jumps to the section and plays");
      t = 3.1; v.dispatchEvent(new w.Event("timeupdate"));
      assert.ok(paused, "stops at the section's end");
      assert.ok(msgs.some(m => m.type === "streamlit:setFrameHeight"), "sets its height");
      assert.deepStrictEqual(errors, [], "no script errors");
      console.log("section marker: all checks passed");
      process.exit(0);
    } catch (e) {
      console.error(e.message || e);
      process.exit(1);
    }
  });
}).catch(e => { console.error(e); process.exit(1); });
