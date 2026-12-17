// Stable names for similar clips. Independent generations of the same prompt are Take 1, Take 2, ... in the
// order they were made; edits keep their take and add a version (Take 2 · v3). Derived from job identity and
// lineage only, so a name never changes when other clips finish.

export interface TakeJob {
  id: string;
  status: string;
  created_ms: number;
  request: { prompt: string };
}
export type Lineage = (id: string) => { parent: string | null; project: string };

const norm = (p: string) => p.trim().toLowerCase().replace(/\s+/g, " ");

export function takeLabels(jobs: TakeJob[], lineage: Lineage): Map<string, string> {
  const byId = new Map(jobs.map((j) => [j.id, j]));
  const roots = jobs.filter((j) => !lineage(j.id).parent).sort((a, b) => a.created_ms - b.created_ms || a.id.localeCompare(b.id));
  const takeOf = new Map<string, number>();
  const counts = new Map<string, number>();
  for (const r of roots) {
    const key = norm(r.request.prompt);
    const n = (counts.get(key) ?? 0) + 1;
    counts.set(key, n);
    takeOf.set(r.id, n);
  }
  const versionsOf = new Map<string, TakeJob[]>();
  for (const j of jobs) {
    const p = lineage(j.id).project;
    versionsOf.set(p, [...(versionsOf.get(p) ?? []), j]);
  }
  const out = new Map<string, string>();
  for (const j of jobs) {
    const { project, parent } = lineage(j.id);
    const root = byId.get(project) ?? (parent ? undefined : j);
    const take = root ? takeOf.get(root.id) : undefined;
    const base = take ? `Take ${take}` : "Edit";
    if (!parent) {
      out.set(j.id, base);
      continue;
    }
    const list = (versionsOf.get(project) ?? []).sort((a, b) => a.created_ms - b.created_ms);
    out.set(j.id, `${base} · v${list.findIndex((x) => x.id === j.id) + 1}`);
  }
  return out;
}
