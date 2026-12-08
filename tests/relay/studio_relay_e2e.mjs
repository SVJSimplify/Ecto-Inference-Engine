import puppeteer from "puppeteer-core";
const b = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", args: ["--no-sandbox"], headless: "new" });
const p = await b.newPage(); await p.setViewport({ width: 1280, height: 720 });
p.on("console", (m) => console.log("console:", m.text()));
await p.goto("http://localhost:1420/");
await p.evaluate(() => { localStorage.setItem("ecto.relay", "http://127.0.0.1:8799"); localStorage.setItem("ecto.kaggleLink", "TESTCODE123"); localStorage.setItem("ecto.target", "kaggle"); });
await p.reload(); await new Promise(r => setTimeout(r, 3000));
console.log("pill:", await p.$eval(".pill", (e) => e.textContent));
await p.type("#prompt", "a red fox in snow");
await p.click(".btn--go");
const t0 = Date.now(); let last = "";
while (Date.now() - t0 < 120000) {
  const s = await p.evaluate(() => (document.querySelector(".live__l")?.textContent || "") + "|" + (document.querySelector(".screen video") ? "VIDEO" : "") + (document.querySelector(".screen--empty p")?.textContent || ""));
  if (s !== last) { console.log(((Date.now() - t0) / 1000).toFixed(1) + "s", s); last = s; }
  if (s.includes("VIDEO") || s.includes("didn't work")) break;
  await new Promise(r => setTimeout(r, 500));
}
await new Promise(r => setTimeout(r, 1500));
await p.screenshot({ path: "/tmp/relay_done.png" });
console.log("video src:", await p.evaluate(() => document.querySelector(".screen video")?.src));
console.log("fixes/actions:", await p.evaluate(() => [...document.querySelectorAll(".clipact button")].map(b => b.textContent).join(", ")));
// reload: clip should come back from local storage
await p.reload(); await new Promise(r => setTimeout(r, 2500));
console.log("after reload video src:", await p.evaluate(() => document.querySelector(".screen video")?.src));
await b.close();
