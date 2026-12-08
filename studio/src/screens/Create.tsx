import { useEffect, useMemo, useRef, useState } from "react";
import { outputUrl, type Job, type JobRequest, type Profile, type Style } from "../engine";
import { ClipActions, ClipThumb, STYLE_NAMES, took, isSharpen } from "../components/Clip";
import { Mark } from "../components/TitleBar";

const STYLES: { id: Style; hint: string; t4: string }[] = [
  { id: "draft", hint: "Quick look. Sharpen the one you like.", t4: "about 15 s" },
  { id: "lightning", hint: "Fastest. Less detail.", t4: "about 14 s" },
  { id: "fastwan", hint: "Clean and natural. The usual pick.", t4: "about 30 s" },
  { id: "quality", hint: "Most detail. Slow.", t4: "about 3 min" },
];

const IDEAS = [
  "A sailboat crossing a calm fjord at dawn, mist on the water",
  "A red fox trotting through fresh snow, low sun, slow motion",
  "Rain on a neon street at night, reflections, handheld camera",
];

interface Props {
  jobs: Job[];
  profile: Profile | null;
  ready: boolean;
  onSubmit: (r: JobRequest) => Promise<Job | null>;
  onCancel: (id: string) => void;
  editing: Job | null;
  setEditing: (j: Job | null) => void;
  prompt: string;
  setPrompt: (p: string) => void;
}

export function Create({ jobs, profile, ready, onSubmit, onCancel, editing, setEditing, prompt, setPrompt }: Props) {
  const [style, setStyle] = useState<Style>("fastwan");
  const [size, setSize] = useState("480p");
  const [seconds, setSeconds] = useState(2);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const box = useRef<HTMLTextAreaElement>(null);
  const onT4 = /T4/i.test(profile?.gpu ?? "");

  const active = jobs.find((j) => j.status === "running") ?? jobs.find((j) => j.status === "queued");
  const done = useMemo(() => jobs.filter((j) => j.status === "done" && j.output), [jobs]);
  const shown = active ?? jobs.find((j) => j.id === selected) ?? done[0];

  useEffect(() => {
    if (active) setSelected(active.id);
  }, [active?.id]);

  useEffect(() => {
    if (editing) box.current?.focus();
  }, [editing]);

  const submit = async (req: JobRequest) => {
    setError("");
    setBusy(true);
    try {
      const job = await onSubmit({ preview: true, ...req });
      if (job) setSelected(job.id);
      return true;
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return false;
    } finally {
      setBusy(false);
    }
  };

  const create = () => {
    const text = prompt.trim();
    if (!text) return box.current?.focus();
    const req: JobRequest = { prompt: text, preset: style, size, seconds };
    if (editing?.output) {
      req.init_video = editing.output;
      req.init_strength = 0.6;
    }
    submit(req).then((ok) => {
      if (!ok) return;
      setPrompt("");
      setEditing(null);
    });
  };

  return (
    <div className="create">
      <section className="stage" aria-label="Clip">
        <Stage job={shown} onCancel={onCancel} />
        {shown?.status === "done" && (
          <div className="stage__below">
            <p className="stage__prompt">{shown.request.prompt}</p>
            <p className="stage__meta">
              {isSharpen(shown) ? "Sharpened" : STYLE_NAMES[shown.request.preset ?? ""] ?? "Custom"} · made in {took(shown)}
            </p>
            <ClipActions
              job={shown}
              onSubmit={submit}
              onEdit={(j) => {
                setEditing(j);
                box.current?.focus();
              }}
            />
          </div>
        )}
        {done.length > 0 && (
          <div className="strip" aria-label="Recent clips">
            {done.slice(0, 12).map((j) => (
              <ClipThumb key={j.id} job={j} active={shown?.id === j.id} onClick={() => setSelected(j.id)} />
            ))}
          </div>
        )}
      </section>

      <aside className="panel">
        <label className="label" htmlFor="prompt">Describe your clip</label>
        {editing && (
          <div className="editing">
            <span>Changing: {editing.request.prompt}</span>
            <button className="link" onClick={() => setEditing(null)}>Start fresh</button>
          </div>
        )}
        <textarea
          id="prompt"
          ref={box}
          value={prompt}
          placeholder={editing ? "What should change? e.g. at night, slower, closer" : IDEAS[0]}
          onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) create();
          }}
        />
        {!prompt && !editing && (
          <div className="ideas">
            {IDEAS.slice(1).map((i) => (
              <button key={i} className="idea" onClick={() => setPrompt(i)}>{i}</button>
            ))}
          </div>
        )}

        <span className="label">Style</span>
        <div className="styles" role="radiogroup" aria-label="Style">
          {STYLES.map((s) => (
            <button
              key={s.id}
              role="radio"
              aria-checked={style === s.id}
              className="style"
              onClick={() => setStyle(s.id)}
            >
              <span className="style__n">{STYLE_NAMES[s.id]}</span>
              <span className="style__h">{s.hint}</span>
              {onT4 && <span className="style__t">{s.t4}</span>}
            </button>
          ))}
        </div>

        <div className="pair">
          <div>
            <span className="label">Size</span>
            <div className="seg" role="radiogroup" aria-label="Size">
              {["480p", "720p"].map((v) => (
                <button key={v} role="radio" aria-checked={size === v} onClick={() => setSize(v)}>{v}</button>
              ))}
            </div>
          </div>
          <div>
            <span className="label">Length</span>
            <div className="seg" role="radiogroup" aria-label="Length">
              {[2, 3, 5].map((v) => (
                <button key={v} role="radio" aria-checked={seconds === v} onClick={() => setSeconds(v)}>{v} s</button>
              ))}
            </div>
          </div>
        </div>

        <button className="btn btn--go" disabled={!ready || busy} onClick={create}>
          {editing ? "Change clip" : "Create clip"}
          <kbd>Ctrl ↵</kbd>
        </button>
        {error && <p className="err" role="alert">{error}</p>}
        {!ready && <p className="hint">Waiting for the engine to start…</p>}
      </aside>
    </div>
  );
}

function Stage({ job, onCancel }: { job?: Job; onCancel: (id: string) => void }) {
  if (!job) {
    return (
      <div className="screen screen--empty">
        <Mark size={44} />
        <p>Your clip plays here.</p>
        <p className="hint">Describe it on the right, pick a style, and press Create.</p>
      </div>
    );
  }
  if (job.status === "done" && job.output) {
    return (
      <div className="screen">
        <video key={job.id} src={outputUrl(job.output)} autoPlay loop muted playsInline controls />
      </div>
    );
  }
  if (job.status === "running" || job.status === "queued") {
    const pct = job.total_steps ? Math.round((100 * (job.step ?? 0)) / job.total_steps) : 0;
    const label =
      job.status === "queued"
        ? "Waiting in line"
        : job.stage === "decoding"
          ? "Finishing the video"
          : job.total_steps
            ? `Step ${job.step ?? 0} of ${job.total_steps}`
            : "Getting ready";
    return (
      <div className="screen screen--live">
        {job.preview ? (
          <img className="screen__preview" src={outputUrl(job.preview, job.step ?? 0)} alt="" />
        ) : (
          <div className="screen__pulse" aria-hidden="true" />
        )}
        <div className="live">
          <div className="live__row">
            <span className="live__l">{label}</span>
            <button className="link" onClick={() => onCancel(job.id)}>Stop</button>
          </div>
          <div className="bar"><i style={{ width: `${Math.max(pct, 3)}%` }} /></div>
        </div>
      </div>
    );
  }
  return (
    <div className="screen screen--empty">
      <p>{job.status === "cancelled" ? "Stopped." : "That one didn't work."}</p>
      {job.error && <p className="hint mono">{job.error.split("\n").slice(-2).join(" ").slice(0, 240)}</p>}
    </div>
  );
}
