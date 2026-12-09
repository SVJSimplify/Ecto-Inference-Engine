// One video, many versions. Every edit makes a new version whose parent is the version it started from;
// a project is a first clip and everything made from it. Kept on this computer (works for local and Kaggle).
import type { Job } from "./engine";

const KEY = "ecto.versions";

export interface VersionInfo {
  parent: string | null;
  project: string;
  /** What this version changed, in the user's words ("warmer colours", "closer shot"). */
  change?: string;
}

type Store = Record<string, VersionInfo>;

function load(): Store {
  try {
    return JSON.parse(localStorage.getItem(KEY) || "{}");
  } catch {
    return {};
  }
}

let cache: Store = load();

export function recordVersion(id: string, parentId: string | null, change?: string) {
  const parent = parentId ? cache[parentId] : undefined;
  cache[id] = { parent: parentId, project: parent?.project ?? parentId ?? id, change };
  try {
    localStorage.setItem(KEY, JSON.stringify(cache));
  } catch {
    /* storage full: versions still work for this session */
  }
}

export function versionInfo(id: string): VersionInfo {
  return cache[id] ?? { parent: null, project: id };
}

/** All versions of the project this clip belongs to, oldest first, numbered v1, v2, ... */
export function projectVersions(job: Job, all: Job[]): { job: Job; n: number; change?: string }[] {
  const project = versionInfo(job.id).project;
  return all
    .filter((j) => versionInfo(j.id).project === project)
    .sort((a, b) => a.created_ms - b.created_ms)
    .map((j, i) => ({ job: j, n: i + 1, change: versionInfo(j.id).change }));
}
