// Talks to the Ecto engine (`ecto serve`). In the desktop app that is the bundled engine on 127.0.0.1:7432,
// or a remote one (a Kaggle or cloud GPU) the user points Settings at. In a browser it is the page's own origin.

export const isDesktop = "__TAURI_INTERNALS__" in window;
const DEFAULT = isDesktop ? "http://127.0.0.1:7432" : "";
const KEY = "ecto.engine";

export function engineUrl(): string {
  try {
    return localStorage.getItem(KEY) || DEFAULT;
  } catch {
    return DEFAULT;
  }
}

export function setEngineUrl(url: string) {
  try {
    const clean = url.trim().replace(/\/+$/, "");
    if (clean && clean !== DEFAULT) localStorage.setItem(KEY, clean);
    else localStorage.removeItem(KEY);
  } catch {
    /* storage can be unavailable; the default still works */
  }
}

export const isLocalEngine = () => /^(https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?)?$/.test(engineUrl());

export type Style = "draft" | "lightning" | "fastwan" | "quality" | "vace";

export interface JobRequest {
  prompt: string;
  preset?: Style;
  size?: string;
  seconds?: number;
  width?: number;
  height?: number;
  upscale?: number;
  seed?: number;
  negative_prompt?: string;
  init_video?: string;
  init_strength?: number;
  decode_latents?: string;
  continue_video?: string;
  vace_video?: string;
  vace_box?: string;
  trim_video?: string;
  trim?: string;
  speed?: number;
  model?: string;
  vae?: string;
  preview?: boolean;
  /** The earlier clip an edit or Sharpen starts from (app-side only; never sent to the engine). */
  source_id?: string;
}

export interface Job {
  id: string;
  status: "queued" | "running" | "done" | "error" | "cancelled";
  request: JobRequest;
  stage?: string | null;
  step?: number | null;
  total_steps?: number | null;
  preview?: string | null;
  output?: string | null;
  /** For Kaggle clips: the file's path on the Kaggle machine (edits and Sharpen run there). */
  remote_output?: string | null;
  metrics?: { ecto?: Metrics } & Metrics | null;
  error?: string | null;
  created_ms: number;
  finished_ms?: number | null;
}

export interface Metrics {
  quality?: { issues?: string[]; warnings?: string[]; fixes?: Fix[] };
  latents_path?: string | null;
  seed?: number;
  frames?: number;
  width?: number;
  height?: number;
}

export interface Fix {
  issue: string;
  title: string;
  label: string;
  change: { negative_add?: string; prompt_add?: string; seed_add?: number; sharpen?: string };
}

export interface Profile {
  gpu?: string;
  vram_gb?: number;
  gpus?: number;
  device?: string;
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(engineUrl() + path, { headers: { "Content-Type": "application/json" }, ...init });
  const body = await r.text();
  if (!r.ok) {
    let msg = body || r.statusText;
    try {
      msg = JSON.parse(body).error ?? msg;
    } catch {
      /* plain text error */
    }
    throw new Error(msg);
  }
  return (body ? JSON.parse(body) : null) as T;
}

/** A video model the engine can run (from /v1/ecto/models). */
export interface VideoModel {
  id: string;
  repo: string;
  family: string;
  min_vram_gb: number;
  /** How it does on a 16 GB T4: "tested", "untested" or "too_big". */
  t4: string;
  note: string;
  licence_accept: boolean;
  downloaded: boolean;
}

/** The fast styles (draft, lightning, fastwan) are built on Wan 2.1 1.3B; other models run "quality". */
export const runsFastStyles = (model: string) => !model || /wan.*1\.3b/i.test(model);

export const api = {
  health: () => call<unknown>("/v1/ecto/health"),
  profile: () => call<Profile>("/v1/ecto/profile"),
  jobs: async () => (await call<{ jobs: Job[] }>("/v1/video/jobs")).jobs ?? [],
  submit: ({ source_id: _drop, ...req }: JobRequest) =>
    call<Job>("/v1/video/jobs", { method: "POST", body: JSON.stringify(req) }),
  /** Older engines list no catalog: Studio then offers the default model only. */
  models: () => call<{ catalog?: VideoModel[] }>("/v1/ecto/models").then((r) => r?.catalog ?? []).catch((): VideoModel[] => []),
  cancel: (id: string) => call<Job>(`/v1/video/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" }),
};

export const fileName = (path: string) => path.split(/[\\/]/).pop() ?? path;
export const outputUrl = (path: string, bust?: string | number) =>
  /^blob:/.test(path)
    ? path
    : /^https?:/.test(path)
      ? path // a clip from the Kaggle relay
      : `${engineUrl()}/v1/video/outputs/${encodeURIComponent(fileName(path))}${bust != null ? `?v=${bust}` : ""}`;

export function metricsOf(job: Job): Metrics {
  const m = job.metrics ?? {};
  return (m.ecto ?? m) as Metrics;
}

/** Live job updates (server-sent events). Returns a function that stops listening. */
export function watchJobs(onJob: (job: Job) => void, onDown: () => void): () => void {
  const es = new EventSource(engineUrl() + "/v1/video/events");
  es.onmessage = (m) => {
    try {
      const ev = JSON.parse(m.data);
      if (ev?.job) onJob(ev.job as Job);
    } catch {
      /* ignore malformed events */
    }
  };
  es.onerror = onDown;
  return () => es.close();
}

/** The same clip as a terminal command, so people can script what they made. */
export function asCommand(r: JobRequest): string {
  const parts = [`ecto run ${JSON.stringify(r.prompt)}`];
  const extra: string[] = [];
  if (r.preset) parts.push(`--preset ${r.preset}`);
  if (r.size) parts.push(`--size ${r.size}`);
  if (r.width && r.height) parts.push(`--width ${r.width} --height ${r.height}`);
  if (r.seconds) parts.push(`--seconds ${r.seconds}`);
  if (r.seed != null) parts.push(`--seed ${r.seed}`);
  if (r.upscale && r.upscale > 1) extra.push(`--upscale ${r.upscale}`);
  if (r.init_video) extra.push(`--init-video ${r.init_video} --init-strength ${r.init_strength ?? 0.6}`);
  return parts.join(" ") + (extra.length ? ` -- ${extra.join(" ")}` : "");
}

/** Turn a clip plus one of its suggested fixes into the next request. */
export function applyFix(job: Job, fix: Fix): JobRequest {
  const r = job.request;
  const m = metricsOf(job);
  const c = fix.change;
  if (c.sharpen && m.latents_path) {
    return { prompt: r.prompt, decode_latents: m.latents_path, vae: c.sharpen, source_id: job.id };
  }
  const next: JobRequest = { prompt: r.prompt, preset: r.preset, size: r.size, seconds: r.seconds, preview: true };
  if (c.prompt_add) next.prompt = `${r.prompt}, ${c.prompt_add}`;
  if (c.negative_add) next.negative_prompt = [r.negative_prompt, c.negative_add].filter(Boolean).join(", ");
  if (c.seed_add) next.seed = (r.seed ?? m.seed ?? Math.floor(Math.random() * 1e6)) + c.seed_add;
  else if (r.seed != null) next.seed = r.seed;
  return next;
}

/** Sharpen: decode the saved draft again with the better decoder. Same scene, no new render. */
export function sharpenRequest(job: Job): JobRequest | null {
  const lat = metricsOf(job).latents_path;
  return lat ? { prompt: job.request.prompt, decode_latents: lat, vae: "full", source_id: job.id } : null;
}
