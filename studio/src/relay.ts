// Kaggle through a relay. The app never connects to Kaggle and Kaggle never connects to the app: both talk to
// ntfy.sh on two private channels named after the link code. The app posts jobs to "-in"; the Kaggle worker
// (bench/kaggle_worker.py) posts progress, previews and finished clips to "-out". Finished clips are copied
// into this computer's storage, because the relay only keeps files for a few hours.
import { useCallback, useEffect, useRef, useState } from "react";
import type { Job, JobRequest, Profile } from "./engine";
import type { EngineStatus } from "./useEngine";
import { linkCode } from "./kaggleLink";

// A self-hosted ntfy server works too: set localStorage "ecto.relay" (and ECTO_RELAY for the worker).
const RELAY = (() => {
  try {
    return localStorage.getItem("ecto.relay") || "https://ntfy.sh";
  } catch {
    return "https://ntfy.sh";
  }
})();
const JOBS_KEY = "ecto.kaggleJobs";
const ALIVE_MS = 50_000;

const topics = (code: string) => ({ inT: `ecto-${code}-in`, outT: `ecto-${code}-out` });

// ---------- clip storage (IndexedDB keeps the video files; localStorage keeps the list) ----------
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
    /* storage full: the list is rebuilt from the relay for the last 12 hours */
  }
}

async function publish(topic: string, payload: unknown) {
  const r = await fetch(`${RELAY}/${topic}`, { method: "POST", body: JSON.stringify(payload) });
  if (!r.ok) throw new Error(`The relay refused the message (${r.status}). Check your internet connection.`);
}

async function upload(topic: string, blob: Blob, name: string): Promise<string> {
  const r = await fetch(`${RELAY}/${topic}`, { method: "PUT", body: blob, headers: { Filename: name } });
  if (!r.ok) throw new Error(`Could not send the earlier clip to Kaggle (${r.status}).`);
  return (await r.json()).attachment.url as string;
}

export async function relaySubmit(req: JobRequest): Promise<Job> {
  const code = linkCode();
  if (!code) throw new Error("Kaggle isn't linked. Link it in Settings.");
  const { inT } = topics(code);
  const id = `k${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
  // Edits and Sharpen start from an earlier clip. Attach this computer's copy, in case Kaggle no longer has it.
  const files: Record<string, string> = {};
  if (req.source_id) {
    const videoField = (["init_video", "continue_video", "vace_video", "trim_video"] as const).find((f) => req[f]);
    const clip = videoField ? await getClip(req.source_id) : null;
    if (clip && videoField) files[videoField] = await upload(inT, clip, `${id}-source.mp4`);
    const lat = req.decode_latents ? await getClip(`${req.source_id}.latents`) : null;
    if (lat) files.decode_latents = await upload(inT, lat, `${id}-source.latents.pt`);
  }
  const job: Job = { id, status: "queued", request: req, stage: "sending to Kaggle", created_ms: Date.now() };
  await publish(inT, { t: "job", id, request: req, files });
  return job;
}

export function relayCancel(id: string): Promise<void> {
  const code = linkCode();
  return code ? publish(topics(code).inT, { t: "cancel", id }) : Promise.resolve();
}

/** Jobs, status and GPU of the linked Kaggle notebook. Same shape as useEngine. */
export function useRelay(enabled: boolean, linkKey: number) {
  const [jobs, setJobs] = useState<Map<string, Job>>(() => new Map(loadJobs().map((j) => [j.id, j])));
  const [lastHello, setLastHello] = useState(0);
  const [profile, setProfile] = useState<Profile | null>(null);
  const [now, setNow] = useState(Date.now());
  const seen = useRef(new Set<string>());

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

  // Restore saved clips from local storage.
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
    if (!enabled || !code) return;
    const { inT, outT } = topics(code);
    const es = new EventSource(`${RELAY}/${outT}/sse?since=12h`);
    es.onmessage = (m) => {
      let ev: { id?: string; event?: string; message?: string; time?: number };
      try {
        ev = JSON.parse(m.data);
      } catch {
        return;
      }
      if (ev.event !== "message" || !ev.id || seen.current.has(ev.id)) return;
      seen.current.add(ev.id);
      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(ev.message ?? "");
      } catch {
        return;
      }
      const at = (ev.time ?? 0) * 1000;
      const id = msg.id as string;
      switch (msg.t) {
        case "hello":
          setLastHello((t) => Math.max(t, at));
          setProfile({ gpu: (msg.gpu as string) ?? undefined, gpus: msg.gpus as number, vram_gb: msg.vram_gb as number });
          break;
        case "bye":
          setLastHello(0);
          break;
        case "queued":
          upsert({ id, stage: "waiting on Kaggle" });
          break;
        case "progress":
          upsert({ id, status: "running", stage: msg.stage as string, step: msg.step as number, total_steps: msg.total as number });
          break;
        case "preview":
          upsert({ id, status: "running", preview: msg.url as string });
          break;
        case "done": {
          const url = msg.url as string;
          upsert({ id, status: "done", stage: null, output: url, remote_output: msg.path as string, metrics: msg.metrics as Job["metrics"], finished_ms: at || Date.now() });
          const latUrl = msg.latents_url as string | undefined;
          if (latUrl)
            fetch(latUrl)
              .then((r) => (r.ok ? r.blob() : Promise.reject()))
              .then((blob) => putClip(`${id}.latents`, blob))
              .catch(() => {});
          fetch(url)
            .then((r) => (r.ok ? r.blob() : Promise.reject()))
            .then(async (blob) => {
              await putClip(id, blob);
              upsert({ id, output: URL.createObjectURL(blob) });
            })
            .catch(() => {});
          break;
        }
        case "error":
          upsert({ id, status: "error", error: msg.error as string, finished_ms: at || Date.now() });
          break;
        case "cancelled":
          upsert({ id, status: "cancelled", stage: null, finished_ms: at || Date.now() });
          break;
      }
    };
    publish(inT, { t: "ping" }).catch(() => {});
    const tick = setInterval(() => setNow(Date.now()), 5000);
    return () => {
      es.close();
      clearInterval(tick);
    };
  }, [enabled, linkKey, upsert]);

  const status: EngineStatus = now - lastHello < ALIVE_MS ? "ready" : lastHello ? "down" : "connecting";
  return { status, profile, jobs, upsert, lastHello };
}
