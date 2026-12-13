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
  /** Long clip: total seconds, made in chunks of `seconds` each continuing the last. */
  long?: number;
  /** One prompt per chunk of a long clip, one per line (missing lines repeat the last). */
  chunk_prompts?: string;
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
  /** Region edit: the clip, and the marked areas as JSON (see RegionPainter). */
  region_video?: string;
  regions?: string;
  trim_video?: string;
  trim?: string;
  speed?: number;
  model?: string;
  vae?: string;
  preview?: boolean;
  /** Image-to-video: a picture on the engine's machine that becomes the first frame. */
  image?: string;
  /** Story: clips to join (paths on the engine's machine), each optionally cut, with a cut or fade between. */
  stitch_videos?: string[];
  stitch_cuts?: string;
  transition?: "cut" | "fade";
  transition_s?: number;
  /** Finish & export: a clip made smoother, sharper, grainier, with sound or as WebM or GIF. */
  post_video?: string;
  export_format?: "mp4" | "webm" | "gif";
  interpolate?: number;
  sharpen?: number;
  grain?: number;
  audio?: "off" | "mmaudio";
  /** The earlier clip an edit or Sharpen starts from (app-side only; never sent to the engine). */
  source_id?: string;
  /** App-side only: the picture for image-to-video before it reaches the engine, and the clips a Story joins. */
  image_ref?: string;
  stitch_ids?: string[];
}

export interface Job {
  id: string;
  status: "queued" | "running" | "done" | "error" | "cancelled";
  request: JobRequest;
  stage?: string | null;
  step?: number | null;
  total_steps?: number | null;
  preview?: string | null;
  /** Finished chunks of a long clip, in order (playable while the rest renders). */
  chunks?: string[] | null;
  output?: string | null;
  /** For Kaggle clips: the file's path on the Kaggle machine (edits and Sharpen run there). */
  remote_output?: string | null;
  metrics?: { ecto?: Metrics } & Metrics | null;
  error?: string | null;
  created_ms: number;
  finished_ms?: number | null;
  /** The last lines of the engine's log for this clip (shown when something went wrong). */
  log_tail?: string[] | null;
}

/** Whether a clip can start now. "starting" covers Python, PyTorch and the GPU warming up. */
export interface WorkerStatus {
  worker: "ready" | "starting" | "failed";
  error?: string | null;
  queued: number;
  running: number;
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

/** A model download on the machine that makes clips (from /v1/ecto/models/pulls, or Kaggle's relay). */
export interface Pull {
  id: string;
  source: string;
  state: "running" | "done" | "error";
  error?: string;
  done_bytes: number;
  total_bytes: number;
  file?: string;
}

/** The fast styles (draft, lightning, fastwan) are built on Wan 2.1 1.3B; other models run "quality". */
export const runsFastStyles = (model: string) => !model || /wan.*1\.3b/i.test(model);

export const api = {
  health: () => call<unknown>("/v1/ecto/health"),
  profile: () => call<Profile>("/v1/ecto/profile"),
  jobs: async () => (await call<{ jobs: Job[] }>("/v1/video/jobs")).jobs ?? [],
  submit: ({ source_id: _drop, image_ref: _img, stitch_ids: _ids, ...req }: JobRequest) =>
    call<Job>("/v1/video/jobs", { method: "POST", body: JSON.stringify(req) }),
  /** Older engines have no status route: treat them as ready. */
  status: () => call<WorkerStatus>("/v1/video/status").catch((): WorkerStatus => ({ worker: "ready", queued: 0, running: 0 })),
  /** Older engines list no catalog: Studio then offers the default model only. */
  models: () => call<{ catalog?: VideoModel[] }>("/v1/ecto/models").then((r) => r?.catalog ?? []).catch((): VideoModel[] => []),
  /** Starts a download on this engine: an Ecto model, a Hugging Face repo or link, or a file URL. */
  pull: (source: string, accept_licence: boolean) =>
    call<{ id: string }>("/v1/ecto/models/pull", { method: "POST", body: JSON.stringify({ source, accept_licence }) }),
  pulls: () => call<{ pulls?: Pull[] }>("/v1/ecto/models/pulls").then((r) => r?.pulls ?? []),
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
  if (r.long) extra.push(`--long ${r.long}`);
  if (r.chunk_prompts) extra.push(`--chunk-prompts ${JSON.stringify(r.chunk_prompts.split("\n").join(" | "))}`);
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

/** Where a finished clip lives on the machine that made it (Kaggle's copy for Kaggle clips). */
export const clipPath = (job: Job) => job.remote_output ?? job.output ?? "";

/** A GIF export shows as a picture, not a video. */
export const isGif = (job: Job) => job.request.export_format === "gif";

/** A no-model finishing step on a done clip: smoother motion, sound, or another format. */
export function finishRequest(job: Job, change: Pick<JobRequest, "interpolate" | "audio" | "export_format" | "sharpen" | "grain">): JobRequest {
  return { prompt: job.request.prompt, post_video: clipPath(job), source_id: job.id, ...change };
}

/** Sends a picture to this engine for image-to-video; returns its path there. */
export async function uploadInput(picture: Blob): Promise<string> {
  const r = await fetch(engineUrl() + "/v1/video/inputs", { method: "POST", body: picture });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || "Could not send the picture");
  return body.path as string;
}

/** A fresh seed for each clip (the engine's own default repeats the same one). */
export const randomSeed = () => Math.floor(Math.random() * 2 ** 31);

/** Saves a clip to this PC: Kaggle clips are copied into the bundled engine's outputs folder first.
 *  Returns the local file path, or null in a browser (where a normal download is used). */
export async function saveLocally(job: Job): Promise<string | null> {
  if (!isDesktop || !job.output) return null;
  if (isLocalEngine() && !/^(blob|https?):/.test(job.output)) return job.output;
  const bytes = await (await fetch(outputUrl(job.output))).arrayBuffer();
  const r = await fetch(`${DEFAULT}/v1/video/outputs/import`, { method: "POST", body: bytes });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error ?? "Could not save the clip");
  return body.path as string;
}

/** Plain words for the engine's stage names. */
export function stageLabel(stage?: string | null): string {
  if (!stage) return "Working";
  const s = stage.toLowerCase();
  if (s.startsWith("downloading")) return stage.replace(/^downloading model/i, "Downloading the model (first time only)");
  const map: Record<string, string> = {
    "starting worker": "Starting the engine",
    loading: "Loading the model",
    generating: "Making frames",
    decoding: "Turning frames into video",
    saving: "Saving",
    audio: "Adding sound",
    trimming: "Trimming",
    "retrying with less memory": "Out of GPU memory, trying again with less",
  };
  return map[s] ?? stage.charAt(0).toUpperCase() + stage.slice(1);
}

/** A plain reason for a failed clip, and one-click changes that usually fix it. */
export function explainError(job: Job): { reason: string; fixes: { label: string; request: JobRequest }[] } {
  const text = `${job.error ?? ""}\n${(job.log_tail ?? []).join("\n")}`.toLowerCase();
  const r = job.request;
  const fixes: { label: string; request: JobRequest }[] = [];
  let reason = job.error?.split("\n").filter(Boolean).pop() ?? "The clip failed.";
  if (/out of memory|cuda oom|outofmemory/.test(text)) {
    reason = "The GPU ran out of memory.";
    if ((r.seconds ?? 0) > 2) fixes.push({ label: "Try shorter", request: { ...r, seconds: Math.max(2, Math.round((r.seconds ?? 4) / 2)) } });
    if (r.size !== "small") fixes.push({ label: "Try smaller", request: { ...r, size: "small", width: undefined, height: undefined } });
  } else if (/no space left|disk quota/.test(text)) {
    reason = "The disk is full. Free some space, then retry.";
  } else if (/connection|timed out|resolve host|403|401/.test(text)) {
    reason = "The model could not be downloaded. Check the connection, then retry.";
  } else if (/no cuda|cuda.*not available|no gpu/.test(text)) {
    reason = "No GPU was found for this clip.";
  }
  return { reason, fixes };
}
