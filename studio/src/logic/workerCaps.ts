// What the Kaggle worker can do. A worker from this release says so in its hello ("protocol" and "features");
// an older worker says nothing and only makes plain clips and simple edits. Studio checks a request against
// this before sending it, so an unsupported job is refused before any GPU time is spent.

export const PROTOCOL = 2;

/** Feature name -> request fields that need it, and how to say it. */
const FEATURES: { id: string; fields: string[]; label: string }[] = [
  { id: "regions", fields: ["regions", "region_video"], label: "edit marked areas" },
  { id: "stitch", fields: ["stitch_videos", "stitch_ids", "transition", "transition_s", "stitch_cuts"], label: "join clips into a story" },
  { id: "post", fields: ["post_video", "export_format"], label: "finish or convert a clip" },
  { id: "long", fields: ["long", "chunk_prompts"], label: "make long clips" },
];
export const ALL_FEATURES = FEATURES.map((f) => f.id);

export interface WorkerCaps {
  protocol: number;
  features: string[];
}

/** Reads the capability part of a worker hello. Older workers have none. */
export function capsOf(hello: Record<string, unknown>): WorkerCaps {
  const protocol = typeof hello.protocol === "number" ? hello.protocol : 1;
  const features = Array.isArray(hello.features) ? hello.features.filter((f): f is string => typeof f === "string") : [];
  return { protocol, features };
}

const used = (v: unknown) => v !== undefined && v !== null && v !== "" && !(Array.isArray(v) && v.length === 0);

/** The first thing this request needs that the worker can't do, or null when it can run. */
export function unsupported(req: Record<string, unknown>, caps: WorkerCaps | null): string | null {
  if (!caps) return null; // not heard from the worker yet: the online check stops the send
  for (const f of FEATURES) {
    if (f.fields.some((k) => used(req[k])) && !caps.features.includes(f.id)) return f.label;
  }
  return null;
}

export const outdatedMessage = (what: string) =>
  `Your Kaggle notebook runs an older Ecto that can't ${what}. Stop the cell, copy the cell from Settings again and run it, then try again. Nothing was sent.`;
