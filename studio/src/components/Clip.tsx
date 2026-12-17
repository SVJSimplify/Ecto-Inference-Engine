import { useBeta } from "../beta";
import { useState } from "react";
import { Media } from "./Media";
import { Icon } from "./Icon";
import { applyFix, asCommand, finishRequest, isGif, isDesktop, metricsOf, outputUrl, saveLocally, sharpenRequest, type Job, type JobRequest } from "../engine";

async function openPath(path: string) {
  const { open } = await import("@tauri-apps/plugin-shell");
  await open(path);
}

const folderOf = (path: string) => path.replace(/[\\/][^\\/]*$/, "") || path;

export const STYLE_NAMES: Record<string, string> = {
  draft: "Draft",
  lightning: "Fast",
  fastwan: "Good",
  quality: "Best",
};

export function took(job: Job): string {
  if (!job.finished_ms) return "";
  return `${Math.max(1, Math.round((job.finished_ms - job.created_ms) / 1000))} s`;
}

export function isSharpen(job: Job) {
  return Boolean(job.request.decode_latents);
}

/** No-model finishing steps on a done clip; each makes a new clip in the Library. */
const FINISH: { label: string; title: string; change: Parameters<typeof finishRequest>[1] }[] = [
  { label: "Smoother", title: "Twice the frames for smoother motion (motion-compensated)", change: { interpolate: 2 } },
  { label: "Crisper", title: "A little sharper, with fine film grain", change: { sharpen: 0.4, grain: 0.15 } },
  { label: "Add sound", title: "A soundtrack made from the prompt (MMAudio: non-commercial use only)", change: { audio: "mmaudio" } },
  { label: "WebM", title: "Smaller file for the web", change: { export_format: "webm" } },
  { label: "GIF", title: "An animated picture, up to 640 px wide", change: { export_format: "gif" } },
];

/** The actions under a finished clip: edit, sharpen, fixes, copy as command. */
export function ClipActions({ job, onSubmit, onEdit }: { job: Job; onSubmit: (r: JobRequest, label?: string) => void; onEdit?: (j: Job) => void }) {
  const beta = useBeta();
  const [copied, setCopied] = useState(false);
  const [saved, setSaved] = useState<string | null>(null);
  const [saveErr, setSaveErr] = useState<string | null>(null);
  const save = async (then: (p: string) => string) => {
    setSaveErr(null);
    try {
      const p = saved ?? (await saveLocally(job));
      if (!p) return;
      setSaved(p);
      await openPath(then(p));
    } catch (e) {
      setSaveErr(e instanceof Error ? e.message : String(e));
    }
  };
  const m = metricsOf(job);
  const sharpen = sharpenRequest(job);
  const fixes = (m.quality?.fixes ?? []).filter((f) => !(f.change.sharpen && !sharpen));

  return (
    <div className="clipact">
      {fixes.length > 0 && (
        <div className="fixes">
          {fixes.map((f) => (
            <button key={f.issue} className="fix" title={f.title} onClick={() => onSubmit({ ...applyFix(job, f), source_id: job.id }, f.label.toLowerCase())}>
              <span className="fix__dot" aria-hidden="true" />
              <span className="fix__t">{f.title}</span>
              <span className="fix__a">{f.label}</span>
            </button>
          ))}
        </div>
      )}
      <div className="row">
        {onEdit && <button className="btn btn--accent" onClick={() => onEdit(job)}><Icon name="edit" size={14} />Edit this video</button>}
        {sharpen && (
          <button className="btn btn--ghost" onClick={() => onSubmit(sharpen, "sharpened")} title="Same scene, more detail. Takes seconds.">
            <Icon name="sharpen" size={14} />Sharpen
          </button>
        )}
        {isDesktop ? (
          <>
            <button className="btn btn--ghost" onClick={() => save((p) => p)}><Icon name="play" size={13} />Open file</button>
            <button className="btn btn--ghost" onClick={() => save(folderOf)}><Icon name="folder" size={14} />Show in folder</button>
          </>
        ) : (
          <a className="btn btn--ghost" href={outputUrl(job.output!)} download><Icon name="download" size={14} />Save</a>
        )}
        <button
          className="btn btn--ghost"
          onClick={async () => {
            await navigator.clipboard.writeText(asCommand(job.request));
            setCopied(true);
            setTimeout(() => setCopied(false), 1400);
          }}
        >
          <Icon name={copied ? "check" : "terminal"} size={14} />
          {copied ? "Copied" : "Copy as command"}
        </button>
      </div>
      {!isGif(job) && (
        <div className="row finish" aria-label="Finish and export">
          <span className="finish__l">Finish</span>
          {FINISH.filter((f) => beta || !f.change.audio).map((f) => (
            <button key={f.label} className="chip" title={f.title} onClick={() => onSubmit(finishRequest(job, f.change), f.label.toLowerCase())}>
              {f.label}
            </button>
          ))}
        </div>
      )}
      {saveErr && <p className="hint hint--err">{saveErr}</p>}
    </div>
  );
}

export function ClipThumb({ job, active, index = 0, label, onClick }: { job: Job; active?: boolean; index?: number; label?: string; onClick: () => void }) {
  return (
    <button
      className={`thumb${active ? " is-active" : ""}`}
      style={{ ["--i" as string]: index }}
      onClick={onClick}
      title={label ? `${label}: ${job.request.prompt}` : job.request.prompt}
      aria-label={label ?? job.request.prompt}
      aria-pressed={active}
    >
      <Media
        job={job}
        muted
        loop
        playsInline
        preload="metadata"
        onMouseEnter={(e) => e.currentTarget.play().catch(() => {})}
        onMouseLeave={(e) => e.currentTarget.pause()}
      />
      {label && <span className="thumb__take">{label}</span>}
      <span className="thumb__tag">{isSharpen(job) ? "Sharpened" : STYLE_NAMES[job.request.preset ?? ""] ?? "Custom"}</span>
      {job.request.seconds && <span className="thumb__dur mono">{job.request.seconds}s</span>}
    </button>
  );
}
