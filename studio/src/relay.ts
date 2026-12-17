// Kaggle through the Ecto relay. Studio and the Kaggle worker never connect to each other: both talk to the
// relay (a Supabase project) over HTTPS on two private channels. Everything is end-to-end encrypted with a
// key derived from the link code, so the relay only stores ciphertext (for 24 hours). Same format as
// bench/relay_client.py:
//   key     = HKDF-SHA256(code, salt "ecto-relay-v1", info "key")  -> AES-256-GCM
//   channel = SHA-256("ecto-relay-v1|<in|out>|" + code), hex        ("in" = app -> worker)
//   message = base64(iv(12) || AES-GCM(json, aad = channel))
//   file    = iv(12) || AES-GCM(bytes, aad = "file:" + path) at clips/<channel>/<random>.bin
//
// Sync: both sides check in every 15 s; 45 s of silence = gone. Switching away, unlinking or closing Studio
// sends "bye" (the worker then stops Studio's clips); stopping the Kaggle cell sends "bye" back.
import { useCallback, useEffect, useRef, useState } from "react";
import type { Job, JobRequest, Profile, Pull } from "./engine";
import type { EngineStatus } from "./useEngine";
import { capsOf, outdatedMessage, unsupported, type WorkerCaps } from "./logic/workerCaps";
import { linkCode } from "./kaggleLink";

const DEFAULT_URL = "https://dpfimpcrnazqaudwsbdj.supabase.co";
const DEFAULT_KEY = "sb_publishable_4jQV2pr6uzxSfgFHX5BfRw_pVAnOGCZ";
const VERSION = "ecto-relay-v1";
const JOBS_KEY = "ecto.kaggleJobs";
const BEAT_MS = 15_000;
const GONE_MS = 45_000;
const MAX_FILE = 50 * 1024 * 1024; // Supabase free plan: 50 MB per file

function setting(key: string, fallback: string) {
  try {
    return localStorage.getItem(key) || fallback;
  } catch {
    return fallback;
  }
}
const relayUrl = () => setting("ecto.relayUrl", DEFAULT_URL); // a self-hosted relay works too
const relayKey = () => setting("ecto.relayKey", DEFAULT_KEY);

// ---------------------------------------------------------------- crypto
const enc = new TextEncoder();
const dec = new TextDecoder();

function b64(bytes: Uint8Array): string {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
function unb64(s: string): Uint8Array<ArrayBuffer> {
  const bin = atob(s);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
async function sha256hex(text: string) {
  const h = new Uint8Array(await crypto.subtle.digest("SHA-256", enc.encode(text)));
  return [...h].map((b) => b.toString(16).padStart(2, "0")).join("");
}
function randomName(n = 24) {
  const a = crypto.getRandomValues(new Uint8Array(n));
  return b64(a).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "").slice(0, n);
}

export interface Link {
  key: CryptoKey;
  inCh: string; // app -> worker
  outCh: string; // worker -> app
}

const linkCache = new Map<string, Promise<Link>>();
export function deriveLink(code: string): Promise<Link> {
  let p = linkCache.get(code);
  if (!p) {
    p = (async () => {
      const ikm = await crypto.subtle.importKey("raw", enc.encode(code), "HKDF", false, ["deriveKey"]);
      const key = await crypto.subtle.deriveKey(
        { name: "HKDF", hash: "SHA-256", salt: enc.encode(VERSION), info: enc.encode("key") },
        ikm,
        { name: "AES-GCM", length: 256 },
        false,
        ["encrypt", "decrypt"],
      );
      return { key, inCh: await sha256hex(`${VERSION}|in|${code}`), outCh: await sha256hex(`${VERSION}|out|${code}`) };
    })();
    linkCache.set(code, p);
  }
  return p;
}

export async function seal(link: Link, obj: unknown, channel: string): Promise<string> {
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const ct = new Uint8Array(
    await crypto.subtle.encrypt({ name: "AES-GCM", iv, additionalData: enc.encode(channel) }, link.key, enc.encode(JSON.stringify(obj))),
  );
  const out = new Uint8Array(12 + ct.length);
  out.set(iv);
  out.set(ct, 12);
  return b64(out);
}

export async function openMsg(link: Link, body: string, channel: string): Promise<Record<string, unknown> | null> {
  try {
    const raw = unb64(body);
    const pt = await crypto.subtle.decrypt({ name: "AES-GCM", iv: raw.slice(0, 12), additionalData: enc.encode(channel) }, link.key, raw.slice(12));
    return JSON.parse(dec.decode(pt));
  } catch {
    return null; // not ours or tampered with: ignore
  }
}

// ---------------------------------------------------------------- relay HTTP
function headers(extra?: Record<string, string>): Record<string, string> {
  const k = relayKey();
  const h: Record<string, string> = { apikey: k, ...extra };
  if (k.startsWith("ey")) h.Authorization = `Bearer ${k}`;
  return h;
}

async function rpc<T>(name: string, args: unknown, keepalive = false): Promise<T> {
  const r = await fetch(`${relayUrl()}/rest/v1/rpc/${name}`, {
    method: "POST",
    headers: headers({ "Content-Type": "application/json" }),
    body: JSON.stringify(args),
    keepalive,
  });
  const text = await r.text();
  if (!r.ok) {
    let msg = text;
    try {
      msg = JSON.parse(text).message ?? text;
    } catch {
      /* plain text */
    }
    throw new Error(`Relay: ${msg || r.status}`);
  }
  return (text ? JSON.parse(text) : null) as T;
}

async function sendMsg(link: Link, obj: Record<string, unknown>, keepalive = false) {
  const body = await seal(link, { ...obj, ts: Date.now() }, link.inCh);
  await rpc<number>("relay_send", { p_channel: link.inCh, p_body: body }, keepalive);
}

/** Send an already sealed message without awaiting anything first: the only kind that still leaves while the
 *  window is closing (encryption is async, so a "bye" sealed on close would never be sent). */
function sendSealedNow(link: Link, body: string) {
  try {
    void fetch(`${relayUrl()}/rest/v1/rpc/relay_send`, {
      method: "POST",
      headers: headers({ "Content-Type": "application/json" }),
      body: JSON.stringify({ p_channel: link.inCh, p_body: body }),
      keepalive: true,
    }).catch(() => {});
  } catch {
    /* closing anyway: the worker notices the silence */
  }
}

async function putFile(link: Link, blob: Blob): Promise<string> {
  if (blob.size > MAX_FILE) throw new Error("This clip is over 50 MB, too big to send to Kaggle.");
  const path = `${link.inCh}/${randomName()}.bin`;
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const ct = new Uint8Array(
    await crypto.subtle.encrypt({ name: "AES-GCM", iv, additionalData: enc.encode(`file:${path}`) }, link.key, await blob.arrayBuffer()),
  );
  const r = await fetch(`${relayUrl()}/storage/v1/object/clips/${path}`, {
    method: "POST",
    headers: headers({ "Content-Type": "application/octet-stream" }),
    body: new Blob([iv, ct], { type: "application/octet-stream" }),
  });
  if (!r.ok) throw new Error(`Could not send the earlier clip to Kaggle (${r.status}).`);
  return path;
}

async function getFile(link: Link, path: string, type: string): Promise<Blob> {
  if (!/^[0-9a-f]{64}\/[A-Za-z0-9_-]{16,80}\.bin$/.test(path)) throw new Error("bad file path");
  const r = await fetch(`${relayUrl()}/storage/v1/object/public/clips/${path}`);
  if (!r.ok) throw new Error(`download failed (${r.status})`);
  const raw = new Uint8Array(await r.arrayBuffer());
  const pt = await crypto.subtle.decrypt({ name: "AES-GCM", iv: raw.slice(0, 12), additionalData: enc.encode(`file:${path}`) }, link.key, raw.slice(12));
  return new Blob([pt], { type });
}

// ---------------------------------------------------------------- clip storage on this computer
function db(): Promise<IDBDatabase> {
  return new Promise((ok, fail) => {
    const r = indexedDB.open("ecto-clips", 1);
    r.onupgradeneeded = () => r.result.createObjectStore("clips");
    r.onsuccess = () => ok(r.result);
    r.onerror = () => fail(r.error);
  });
}
async function putClip(id: string, blob: Blob) {
  const d = await db();
  await new Promise<void>((ok, fail) => {
    const tx = d.transaction("clips", "readwrite");
    tx.objectStore("clips").put(blob, id);
    tx.oncomplete = () => ok();
    tx.onerror = () => fail(tx.error);
  });
}
async function getClip(id: string): Promise<Blob | null> {
  const d = await db();
  return new Promise((ok) => {
    const r = d.transaction("clips").objectStore("clips").get(id);
    r.onsuccess = () => ok((r.result as Blob) ?? null);
    r.onerror = () => ok(null);
  });
}

function loadJobs(): Job[] {
  try {
    return JSON.parse(localStorage.getItem(JOBS_KEY) || "[]");
  } catch {
    return [];
  }
}
function saveJobs(jobs: Map<string, Job>) {
  try {
    const keep = [...jobs.values()]
      .sort((a, b) => b.created_ms - a.created_ms)
      .slice(0, 300)
      .map((j) => ({ ...j, output: j.output?.startsWith("blob:") ? `idb:${j.id}` : j.output, preview: null }));
    localStorage.setItem(JOBS_KEY, JSON.stringify(keep));
  } catch {
    /* storage full */
  }
}
const cursorKey = (ch: string) => `ecto.relayCursor.${ch.slice(0, 16)}`;

// ---------------------------------------------------------------- public API
let current: { link: Link; online: boolean; connecting: boolean } | null = null;
/** What the connected worker said it can do, from its latest live hello. */
let workerCaps: WorkerCaps | null = null;

/** Pictures for image-to-video waiting to go to Kaggle with their job (key: JobRequest.image_ref). */
export const pendingImages = new Map<string, Blob>();

export async function relaySubmit(req: JobRequest): Promise<Job> {
  const code = linkCode();
  if (!code) throw new Error("Kaggle isn't linked. Link it in Settings.");
  if (current && !current.online)
    throw new Error(
      current.connecting
        ? "Still connecting to Kaggle. Make sure the Ecto cell is running in your notebook, then try again."
        : "Kaggle is offline. Run the Ecto cell in your notebook, then try again.",
    );
  const missing = unsupported(req as unknown as Record<string, unknown>, workerCaps);
  if (missing) throw new Error(outdatedMessage(missing));
  const link = await deriveLink(code);
  const id = `k${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
  // Edits start from an earlier clip: attach this computer's copy, in case Kaggle no longer has it.
  const files: Record<string, string> = {};
  if (req.source_id) {
    const videoField = (["init_video", "continue_video", "vace_video", "trim_video", "region_video", "post_video"] as const).find((f) => req[f]);
    const clip = videoField ? await getClip(req.source_id) : null;
    if (clip && videoField) files[videoField] = await putFile(link, clip);
    const lat = req.decode_latents ? await getClip(`${req.source_id}.latents`) : null;
    if (lat) files.decode_latents = await putFile(link, lat);
  }
  // Image-to-video: the picture goes with the job. A Story: this computer's copy of each clip, in case Kaggle lost it.
  if (req.image_ref && pendingImages.has(req.image_ref)) files.image = await putFile(link, pendingImages.get(req.image_ref)!);
  for (const [i, sid] of (req.stitch_ids ?? []).entries()) {
    const clip = await getClip(sid);
    if (clip) files[`stitch.${i}`] = await putFile(link, clip);
  }
  const { image_ref: _img, stitch_ids: _ids, ...request } = req;
  if (_img) request.image = "picture"; // replaced by the worker with the file it receives
  await sendMsg(link, { t: "job", id, request, files });
  return { id, status: "queued", request: req, stage: "sending to Kaggle", created_ms: Date.now() };
}

/** Downloads a model onto the linked Kaggle notebook; progress comes back as "pull" messages. */
export async function relayPull(source: string, accept_licence: boolean): Promise<string> {
  const code = linkCode();
  if (!code) throw new Error("Kaggle isn't linked. Link it in Settings.");
  if (!current?.online) throw new Error("Kaggle is offline. Run the Ecto cell in your notebook, then try again.");
  const id = `p${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
  await sendMsg(await deriveLink(code), { t: "pull", id, source, accept_licence });
  return id;
}

export async function relayCancel(id: string): Promise<void> {
  const code = linkCode();
  if (code) await sendMsg(await deriveLink(code), { t: "cancel", id });
}

/** Tell the worker Studio is gone (switching to this computer, unlinking, new code). */
export async function relayBye(code = linkCode()): Promise<void> {
  if (!code) return;
  try {
    await sendMsg(await deriveLink(code), { t: "bye" }, true);
  } catch {
    /* offline: the worker notices the silence within 45 s */
  }
}

/** Jobs, status and GPU of the linked Kaggle notebook, kept in sync both ways. Same shape as useEngine. */
export function useRelay(enabled: boolean, linkKey: number) {
  const [jobs, setJobs] = useState<Map<string, Job>>(() => new Map(loadJobs().map((j) => [j.id, j])));
  const [lastHello, setLastHello] = useState(0);
  const [bye, setBye] = useState(false);
  const [relayError, setRelayError] = useState("");
  const [profile, setProfile] = useState<Profile | null>(null);
  const [now, setNow] = useState(Date.now());
  const [pulls, setPulls] = useState<Map<string, Pull>>(new Map());
  const previewUrls = useRef(new Map<string, string>());
  const jobsRef = useRef(jobs);
  jobsRef.current = jobs;

  const upsert = useCallback((job: Partial<Job> & { id: string }) => {
    setJobs((prev) => {
      const old = prev.get(job.id);
      if (!old && !job.request) return prev; // events for jobs this app doesn't know
      const next = new Map(prev);
      next.set(job.id, { ...(old as Job), ...job } as Job);
      saveJobs(next);
      return next;
    });
  }, []);

  // Restore saved clips from this computer.
  useEffect(() => {
    if (!enabled) return;
    loadJobs()
      .filter((j) => j.output?.startsWith("idb:"))
      .forEach(async (j) => {
        const blob = await getClip(j.id);
        if (blob) upsert({ id: j.id, output: URL.createObjectURL(blob) });
      });
  }, [enabled, upsert]);

  useEffect(() => {
    const code = linkCode();
    if (!enabled || !code) {
      current = null;
      return;
    }
    let stopped = false;
    let timer: number | undefined;
    let beat: number | undefined;
    setLastHello(0);
    setBye(false);

    (async () => {
      const link = await deriveLink(code);
      if (stopped) return;
      current = { link, online: false, connecting: true };
      // Messages up to the current head are history (catch-up); only later ones say the notebook is live now.
      // Uses the relay's message order, not clocks, so a computer with a wrong clock still connects.
      let liveFrom = Number.MAX_SAFE_INTEGER;
      for (let i = 0; i < 3 && liveFrom === Number.MAX_SAFE_INTEGER && !stopped; i++) {
        try {
          liveFrom = Number(await rpc<number>("relay_head", { p_channel: link.outCh })) || 0;
        } catch (e) {
          setRelayError(e instanceof Error ? e.message : String(e));
          await new Promise((r) => setTimeout(r, 2000));
        }
      }
      if (liveFrom === Number.MAX_SAFE_INTEGER) liveFrom = 0;
      let after = 0;
      try {
        after = Number(localStorage.getItem(cursorKey(link.outCh)) || 0);
      } catch {
        /* start from the beginning (the last 24 hours) */
      }

      const missing = new Map<string, number>(); // job id -> live hellos in a row that didn't list it
      const handle = async (msg: Record<string, unknown>, rowAt: number, live: boolean) => {
        const id = msg.id as string;
        switch (msg.t) {
          case "hello":
            // Only a live hello counts: replayed ones are history.
            if (live) {
              setLastHello(Date.now());
              workerCaps = capsOf(msg);
              setBye(false);
              if (Array.isArray(msg.jobs)) lostJobs(msg.jobs as string[]);
            }
            setProfile({ gpu: (msg.gpu as string) ?? undefined, gpus: msg.gpus as number, vram_gb: msg.vram_gb as number });
            break;
          case "bye":
            if (live) setBye(true);
            break;
          case "queued":
            upsert({ id, stage: "waiting on Kaggle" });
            break;
          case "progress":
            upsert({ id, status: "running", stage: msg.stage as string, step: msg.step as number, total_steps: msg.total as number });
            break;
          case "preview":
            if (!live) break;
            try {
              const blob = await getFile(link, msg.file as string, "image/jpeg");
              const url = URL.createObjectURL(blob);
              const old = previewUrls.current.get(id);
              if (old) URL.revokeObjectURL(old);
              previewUrls.current.set(id, url);
              upsert({ id, status: "running", preview: url });
            } catch {
              /* a missed preview is fine */
            }
            break;
          case "done": {
            upsert({ id, status: "running", stage: "receiving the clip", remote_output: msg.path as string });
            try {
              const fmt = (jobsRef.current.get(id)?.request.export_format ?? "mp4") as string;
              const blob = await getFile(link, msg.file as string, fmt === "gif" ? "image/gif" : `video/${fmt}`);
              await putClip(id, blob);
              upsert({ id, status: "done", stage: null, output: URL.createObjectURL(blob), metrics: msg.metrics as Job["metrics"],
                finished_ms: rowAt || Date.now() });
            } catch (e) {
              upsert({ id, status: "error", stage: null, error: `The clip was made but couldn't be downloaded: ${e instanceof Error ? e.message : e}` });
            }
            if (msg.latents_file) {
              getFile(link, msg.latents_file as string, "application/octet-stream")
                .then((b) => putClip(`${id}.latents`, b))
                .catch(() => {});
            }
            break;
          }
          case "error":
            upsert({ id, status: "error", stage: null, error: msg.error as string, finished_ms: rowAt || Date.now() });
            break;
          case "cancelled":
            upsert({ id, status: "cancelled", stage: null, finished_ms: rowAt || Date.now() });
            break;
          case "pull":
            if (live)
              setPulls((prev) => new Map(prev).set(id, {
                id, source: String(msg.source ?? ""), state: msg.state as Pull["state"], error: (msg.error as string) || "",
                done_bytes: Number(msg.done) || 0, total_bytes: Number(msg.total) || 0, file: (msg.file as string) || "",
              }));
            break;
        }
      };

      // A clip the notebook doesn't list in two check-ins in a row is gone (the notebook restarted mid-clip).
      const lostJobs = (theirs: string[]) => {
        const have = new Set(theirs);
        setJobs((prev) => {
          let next: Map<string, Job> | null = null;
          for (const j of prev.values()) {
            const waiting = (j.status === "queued" || j.status === "running") && !j.remote_output;
            if (!waiting || have.has(j.id)) {
              missing.delete(j.id);
              continue;
            }
            const n = (missing.get(j.id) ?? 0) + 1;
            missing.set(j.id, n);
            if (n >= 2) {
              next ??= new Map(prev);
              next.set(j.id, { ...j, status: "error", stage: null, preview: null,
                error: "Kaggle lost this clip (the notebook restarted or was stopped). Try again.", finished_ms: Date.now() });
              missing.delete(j.id);
            }
          }
          if (!next) return prev;
          saveJobs(next);
          return next;
        });
      };

      const poll = async () => {
        if (stopped) return;
        try {
          const rows = await rpc<{ id: number; body: string; at: string }[]>("relay_poll", { p_channel: link.outCh, p_after: after });
          for (const row of rows ?? []) {
            after = Math.max(after, row.id);
            const msg = await openMsg(link, row.body, link.outCh);
            if (msg) await handle(msg, Date.parse(row.at) || Date.now(), row.id > liveFrom);
          }
          try {
            localStorage.setItem(cursorKey(link.outCh), String(after));
          } catch {
            /* fine */
          }
          setRelayError("");
        } catch (e) {
          setRelayError(e instanceof Error ? e.message : String(e));
        }
        if (!stopped) timer = window.setTimeout(poll, document.hidden ? 4000 : 1000);
      };

      const sealBye = async () => {
        byeBody = await seal(link, { t: "bye", ts: Date.now() }, link.inCh).catch(() => byeBody);
      };
      await sealBye();
      setRelayError("");
      current.connecting = true;
      await sendMsg(link, { t: "ping" }).catch(() => {}); // the worker answers right away if it's running
      poll();
      beat = window.setInterval(() => {
        sendMsg(link, { t: "hello" }).catch(() => {});
        void sealBye();
      }, BEAT_MS);
      window.setTimeout(() => {
        if (current) current.connecting = false;
      }, GONE_MS);
    })();

    let byeBody = "";
    const onUnload = () => {
      const link = current?.link;
      if (link && byeBody) sendSealedNow(link, byeBody);
    };
    window.addEventListener("beforeunload", onUnload);
    const tick = window.setInterval(() => setNow(Date.now()), 3000);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
      window.clearInterval(beat);
      window.clearInterval(tick);
      window.removeEventListener("beforeunload", onUnload);
      current = null;
    };
  }, [enabled, linkKey, upsert]);

  const alive = !bye && now - lastHello < GONE_MS && lastHello > 0;
  if (current) {
    current.online = alive;
    if (alive || bye) current.connecting = false;
  }
  const status: EngineStatus = alive ? "ready" : lastHello || bye ? "down" : "connecting";
  return { status, profile, jobs, upsert, lastHello, relayError, stoppedByKaggle: bye, pulls };
}
