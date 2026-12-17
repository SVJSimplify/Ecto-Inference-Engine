import { useMemo, useState } from "react";
import { type Job, type JobRequest } from "../engine";
import { ClipActions, STYLE_NAMES, isSharpen, took } from "../components/Clip";
import { Media } from "../components/Media";
import { Icon } from "../components/Icon";
import { takeLabels } from "../logic/takes";
import { versionInfo } from "../versions";

const FILTERS = [
  { id: "all", label: "All" },
  { id: "draft", label: "Draft" },
  { id: "lightning", label: "Fast" },
  { id: "fastwan", label: "Good" },
  { id: "quality", label: "Best" },
] as const;

function ago(ms: number) {
  const s = Math.max(1, Math.round((Date.now() - ms) / 1000));
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return new Date(ms).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

export function Library({ jobs, onSubmit, onEdit }: { jobs: Job[]; onSubmit: (r: JobRequest) => void; onEdit: (j: Job) => void }) {
  const [q, setQ] = useState("");
  const [filter, setFilter] = useState<(typeof FILTERS)[number]["id"]>("all");
  const [open, setOpen] = useState<Job | null>(null);
  const names = useMemo(() => takeLabels(jobs, versionInfo), [jobs]);
  const clips = useMemo(
    () =>
      jobs.filter(
        (j) => j.status === "done" && j.output && j.request.prompt.toLowerCase().includes(q.trim().toLowerCase()) &&
          (filter === "all" || j.request.preset === filter),
      ),
    [jobs, q, filter],
  );

  const total = jobs.filter((j) => j.status === "done" && j.output).length;
  return (
    <div className="library">
      <div className="library__head">
        <div>
          <h1>Library</h1>
          <p className="hint">{total} {total === 1 ? "clip" : "clips"} on this computer</p>
        </div>
        <label className="search">
          <Icon name="search" size={15} />
          <input type="search" placeholder="Search prompts" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search by words in the prompt" />
        </label>
      </div>
      <div className="filters" role="tablist" aria-label="Filter by quality">
        {FILTERS.map((f) => (
          <button key={f.id} role="tab" aria-selected={filter === f.id} className="chip" onClick={() => setFilter(f.id)}>{f.label}</button>
        ))}
      </div>
      {clips.length === 0 ? (
        <div className="empty">
          <span className="empty__ico"><Icon name={q || filter !== "all" ? "search" : "library"} size={22} /></span>
          <p className="empty__t">{q || filter !== "all" ? "No clip matches that" : "No clips yet"}</p>
          <p className="hint">{q || filter !== "all" ? "Try other words or another filter." : "Clips you make on the Create tab are kept here."}</p>
        </div>
      ) : (
        <div className="grid">
          {clips.map((j, i) => (
            <button key={j.id} className="card" style={{ ["--i" as string]: Math.min(i, 12) }} onClick={() => setOpen(j)}>
              <Media
                job={j}
                muted
                loop
                playsInline
                preload="metadata"
                onMouseEnter={(e) => e.currentTarget.play().catch(() => {})}
                onMouseLeave={(e) => e.currentTarget.pause()}
              />
              <span className="card__badges">
                <span className="thumb__tag">{isSharpen(j) ? "Sharpened" : STYLE_NAMES[j.request.preset ?? ""] ?? "Custom"}</span>
                {j.request.seconds && <span className="thumb__dur mono">{j.request.seconds}s</span>}
              </span>
              <span className="card__p">{names.get(j.id) && <b>{names.get(j.id)} · </b>}{j.request.prompt}</span>
              <span className="card__m">
                <span>{ago(j.created_ms)}</span>
                <span><Icon name="clock" size={11} />{took(j)}</span>
              </span>
            </button>
          ))}
        </div>
      )}

      {open && (
        <div className="sheet" role="dialog" aria-modal="true" aria-label="Clip" onClick={() => setOpen(null)}>
          <div className="sheet__in" onClick={(e) => e.stopPropagation()}>
            <Media job={open} autoPlay loop controls playsInline />
            <div className="sheet__meta">
              <p className="stage__prompt">{open.request.prompt}</p>
              <div className="meta">
                <span className="tag tag--accent">{isSharpen(open) ? "Sharpened" : STYLE_NAMES[open.request.preset ?? ""] ?? "Custom"}</span>
                {open.request.size && <span className="tag">{open.request.size}</span>}
                <span className="tag"><Icon name="clock" size={12} />made in {took(open)}</span>
              </div>
            </div>
            <ClipActions
              key={open.id}
              job={open}
              onSubmit={(r) => {
                onSubmit(r);
                setOpen(null);
              }}
              onEdit={(j) => {
                onEdit(j);
                setOpen(null);
              }}
            />
            <button className="sheet__x" aria-label="Close" onClick={() => setOpen(null)}>
              <Icon name="x" size={14} />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
