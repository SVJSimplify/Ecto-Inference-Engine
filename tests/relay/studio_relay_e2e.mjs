// E2E: mock relay (tests/relay/mock_relay.py :8798) + ecto serve :7433 (tiny models) + bench/kaggle_worker.py + vite :1420. Needs puppeteer-core.
import puppeteer from "puppeteer-core";
const b = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", args: ["--no-sandbox"], headless: "new" });
const p = await b.newPage(); await p.setViewport({ width: 1280, height: 800 });
p.on("pageerror", e => console.log("PAGEERR", e.message));
await p.goto("http://localhost:1420/");
await p.evaluate(() => { localStorage.clear(); localStorage.setItem("ecto.relayUrl", "http://127.0.0.1:8798"); localStorage.setItem("ecto.relayKey", "testkey"); localStorage.setItem("ecto.kaggleLink", "TESTCODE1234567890abcd"); localStorage.setItem("ecto.target", "kaggle"); });
await p.reload();
await p.waitForFunction(() => /Kaggle ·/.test(document.querySelector(".pill")?.textContent || ""), { timeout: 20000 });
console.log("status:", await p.$eval(".pill", e => e.textContent));
const waitDone = (n) => p.waitForFunction((n) => document.querySelectorAll(".strip .thumb").length >= n && !document.querySelector(".live"), { timeout: 120000 }, n);
const tab = async (t) => { const [x] = await p.$$(`xpath/.//button[contains(@class,'chip') and normalize-space(.)='${t}']`); await x.click(); await new Promise(r => setTimeout(r, 300)); };
const idea = async (t) => { const [x] = await p.$$(`xpath/.//button[contains(@class,'idea-chip') and contains(., '${t}')]`); await x.click(); };
await p.type("#prompt", "a lake at dawn"); await p.click(".btn--go"); await waitDone(1); await new Promise(r => setTimeout(r, 500));
await idea("warm golden"); await waitDone(2); await new Promise(r => setTimeout(r, 500));
await tab("Remove"); await idea("the boat"); await waitDone(3); await new Promise(r => setTimeout(r, 500));
await tab("Longer"); let [mk] = await p.$$("xpath/.//button[normalize-space(.)='Make new version']"); await mk.click(); await waitDone(4); await new Promise(r => setTimeout(r, 500));
await tab("Trim & speed"); [mk] = await p.$$("xpath/.//button[normalize-space(.)='Make new version']"); await mk.click(); await waitDone(5);
console.log("versions:", await p.evaluate(() => [...document.querySelectorAll(".ver")].map(v => v.textContent).join(" | ")));
console.log("err:", await p.evaluate(() => document.querySelector(".err")?.textContent || "none"));
// switch to This computer -> worker should hear bye
await p.evaluate(() => { localStorage.setItem("ecto.target", "local"); });
const [st] = await p.$$("xpath/.//button[contains(@class,'tab') and normalize-space(.)='Settings']"); await st.click(); await new Promise(r => setTimeout(r, 500));
const [loc] = await p.$$("xpath/.//button[normalize-space(.)='This computer']"); await loc.click(); await new Promise(r => setTimeout(r, 2500));
await b.close();
