import { useMemo, useState } from "react";
import { outputUrl, type Job, type JobRequest } from "../engine";
import { ClipActions, STYLE_NAMES, isSharpen, took } from "../components/Clip";

export function Library({ jobs, onSubmit, onEdit }: { jobs: Job[]; onSubmit: (r: JobRequest) => void; onEdit: (j: Job) => void }) {
  const [q, setQ] = useState("");
  const [open, setOpen] = useState<Job | null>(null);
  const clips = useMemo(
    () =>
      jobs.filter(
        (j) => j.status === "done" && j.output && j.request.prompt.toLowerCase().includes(q.trim().toLowerCase()),
      ),
    [jobs, q],
  );

  return (
    <div className="library">
      <div className="library__head">
        <h1>Your clips</h1>
        <input className="search" type="search" placeholder="Search by words in the prompt" value={q} onChange={(e) => setQ(e.target.value)} />
      </div>
      {clips.length === 0 ? (
        <p className="hint">{q ? "No clip matches that." : "Nothing here yet. Make a clip on the Create tab."}</p>
      ) : (
        <div className="grid">
          {clips.map((j, i) => (
            <button key={j.id} className="card" style={{ ["--i" as string]: Math.min(i, 12) }} onClick={() => setOpen(j)}>
              <video
                src={outputUrl(j.output!)}
                muted
                loop
                playsInline
                preload="metadata"
                onMouseEnter={(e) => e.currentTarget.play().catch(() => {})}
                onMouseLeave={(e) => e.currentTarget.pause()}
              />
              <span className="card__p">{j.request.prompt}</span>
              <span className="card__m">
                {isSharpen(j) ? "Sharpened" : STYLE_NAMES[j.request.preset ?? ""] ?? "Custom"} · {took(j)}
              </span>
            </button>
          ))}
        </div>
      )}

      {open && (
        <div className="sheet" role="dialog" aria-modal="true" aria-label="Clip" onClick={() => setOpen(null)}>
          <div className="sheet__in" onClick={(e) => e.stopPropagation()}>
            <video src={outputUrl(open.output!)} autoPlay loop controls playsInline />
            <p className="stage__prompt">{open.request.prompt}</p>
            <ClipActions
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
              <svg viewBox="0 0 12 12"><path d="M2.5 2.5l7 7M9.5 2.5l-7 7" /></svg>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
