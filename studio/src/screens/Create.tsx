import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { explainError, outputUrl, randomSeed, stageLabel, type Job, type JobRequest, type Profile, type Style, type WorkerStatus } from "../engine";
import { ClipActions, ClipThumb, STYLE_NAMES, took, isSharpen } from "../components/Clip";
import { Seg } from "../components/Seg";
import { EditPanel, needsBox, type Box, type Kind } from "../components/EditPanel";
import { projectVersions, recordVersion } from "../versions";
import { Mark } from "../components/TitleBar";

const STYLES: { id: Style; hint: string; t4: string }[] = [
  { id: "draft", hint: "Quick look. Sharpen the one you like.", t4: "about 15 s" },
  { id: "lightning", hint: "Fastest. Less detail.", t4: "about 14 s" },
  { id: "fastwan", hint: "Clean and natural. The usual pick.", t4: "about 30 s" },
  { id: "quality", hint: "Most detail. Slow.", t4: "about 3 min" },
];

type Shape = "wide" | "tall" | "square";
const SIZES = ["360p", "480p", "540p", "720p", "1080p"] as const;
const SHAPES: { value: Shape; label: string; title: string }[] = [
  { value: "wide", label: "Wide", title: "16:9, for screens and YouTube" },
  { value: "tall", label: "Tall", title: "9:16, for phones, Reels and Shorts" },
  { value: "square", label: "Square", title: "1:1, for feeds" },
];
const snap16 = (n: number) => Math.max(16, Math.round(n / 16) * 16);

/** The size request: wide uses the engine's own sizes; tall and square send width and height.
 *  1080p renders at half size and upscales x2 (the model was trained small). */
function shapeRequest(shape: Shape, size: string): Partial<JobRequest> {
  if (shape === "wide") return { size };
  const short = parseInt(size, 10);
  const big = short >= 1080;
  const base = big ? short / 2 : short;
  const s = snap16(base);
  const l = snap16((base * 16) / 9);
  const dims = shape === "tall" ? { width: s, height: l } : { width: s, height: s };
  return big ? { ...dims, upscale: 2 } : dims;
}

const IDEAS = [
  "A sailboat crossing a calm fjord at dawn, mist on the water",
  "A red fox trotting through fresh snow, low sun, slow motion",
  "Rain on a neon street at night, reflections, handheld camera",
];

interface Props {
  jobs: Job[];
  profile: Profile | null;
  ready: boolean;
  worker?: WorkerStatus | null;
  onSubmit: (r: JobRequest) => Promise<Job | null>;
  onCancel: (id: string) => void;
  editing: Job | null;
  setEditing: (j: Job | null) => void;
  prompt: string;
  setPrompt: (p: string) => void;
}

export function Create({ jobs, profile, ready, worker, onSubmit, onCancel, editing, setEditing, prompt, setPrompt }: Props) {
  const [style, setStyle] = useState<Style>("fastwan");
  const [size, setSize] = useState<string>("480p");
  const [shape, setShape] = useState<Shape>("wide");
  const [seconds, setSeconds] = useState(2);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [stopping, setStopping] = useState<Set<string>>(new Set());
  const [seed, setSeed] = useState<number>(randomSeed);
  const [lockSeed, setLockSeed] = useState(false);
  const [logOpen, setLogOpen] = useState(false);
  const queued = jobs.filter((j) => j.status === "queued").length;
  const failed = worker?.worker === "failed";
  const [kind, setKind] = useState<Kind>("look");
  const [area, setArea] = useState<Box>({ x: 0.3, y: 0.3, w: 0.4, h: 0.4 });
  const box = useRef<HTMLTextAreaElement>(null);
  const onT4 = /T4/i.test(profile?.gpu ?? "");

  const active = jobs.find((j) => j.status === "running") ?? jobs.find((j) => j.status === "queued");
  const done = useMemo(() => jobs.filter((j) => j.status === "done" && j.output), [jobs]);
  const shown = active ?? jobs.find((j) => j.id === selected) ?? done[0];

  useEffect(() => {
    if (active) setSelected(active.id);
  }, [active?.id]);

  // A stop is over once the clip is no longer running (stopped, finished or failed).
  useEffect(() => {
    setStopping((s) => {
      const left = new Set([...s].filter((id) => ["running", "queued"].includes(jobs.find((j) => j.id === id)?.status ?? "")));
      return left.size === s.size ? s : left;
    });
  }, [jobs]);

  // "Edit" from the Library: show that clip here, with its edit panel.
  useEffect(() => {
    if (!editing) return;
    setSelected(editing.id);
    setEditing(null);
  }, [editing]);

  const submit = async (req: JobRequest, change?: string) => {
    setError("");
    setBusy(true);
    try {
      const job = await onSubmit({ preview: true, ...req });
      if (job) {
        recordVersion(job.id, req.source_id ?? null, change);
        setSelected(job.id);
      }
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
    if (!text) {
      setError("Describe your clip first: type what you want to see.");
      box.current?.classList.remove("shake");
      void box.current?.offsetWidth;
      box.current?.classList.add("shake");
      return box.current?.focus();
    }
    const req: JobRequest = { prompt: text, preset: style, seconds, ...shapeRequest(shape, size), seed };
    submit(req).then((ok) => {
      if (ok && !lockSeed) setSeed(randomSeed());
    });
  };

  /** Four takes of the same prompt with different seeds; they wait in line and land in the Library. */
  const variations = async () => {
    const text = prompt.trim();
    if (!text) return create();
    for (let i = 0; i < 4; i++) {
      const ok = await submit({ prompt: text, preset: style, seconds, ...shapeRequest(shape, size), seed: randomSeed() });
      if (!ok) break;
    }
  };

  const retry = (j: Job, req?: JobRequest) => void submit({ ...(req ?? j.request), source_id: undefined });
  const editPrompt = (j: Job) => {
    setPrompt(j.request.prompt);
    box.current?.focus();
  };

  return (
    <div className="create">
      <section className="stage" aria-label="Clip">
        <Stage
          job={shown}
          box={needsBox(kind) ? area : null}
          setBox={setArea}
          stopping={!!shown && stopping.has(shown.id)}
          onCancel={(id) => {
            setStopping((s) => new Set(s).add(id));
            onCancel(id);
          }}
          onRetry={retry}
          onEditPrompt={editPrompt}
          logOpen={logOpen}
          setLogOpen={setLogOpen}
        />
        {shown?.status === "done" && (
          <div className="stage__below">
            <p className="stage__prompt">{shown.request.prompt}</p>
            <p className="stage__meta">
              {isSharpen(shown) ? "Sharpened" : STYLE_NAMES[shown.request.preset ?? ""] ?? "Custom"} · made in {took(shown)}
            </p>
            <Versions job={shown} all={jobs} onPick={setSelected} />
            <EditPanel job={shown} kind={kind} setKind={setKind} box={area} onEdit={(req, change) => void submit(req, change)} />
            <ClipActions job={shown} onSubmit={(r, label) => void submit(r, label)} />
          </div>
        )}
        {done.length > 0 && (
          <div className="strip" aria-label="Recent clips">
            {done.slice(0, 12).map((j, i) => (
              <ClipThumb key={j.id} index={i} job={j} active={shown?.id === j.id} onClick={() => setSelected(j.id)} />
            ))}
          </div>
        )}
      </section>

      <aside className="panel">
        <label className="label" htmlFor="prompt">Describe your clip</label>
        <textarea
          id="prompt"
          ref={box}
          value={prompt}
          placeholder={IDEAS[0]}
          onChange={(e) => {
            setPrompt(e.target.value);
            if (error) setError("");
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) create();
          }}
        />
        {!prompt && (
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
              title={s.hint}
              onClick={() => setStyle(s.id)}
            >
              <span className="style__n">{STYLE_NAMES[s.id]}</span>
              <span className="style__h">{s.hint}</span>
              {onT4 && <span className="style__t">{s.t4}</span>}
            </button>
          ))}
        </div>

        <span className="label">Shape</span>
        <Seg label="Shape" value={shape} options={SHAPES} onChange={setShape} />

        <span className="label">Size</span>
        <Seg label="Size" value={size} options={SIZES.map((v) => ({ value: v, label: v }))} onChange={setSize} />
        {(size === "720p" || size === "1080p") && <p className="note">Bigger sizes take a lot longer. 1080p is made at 540p and sharpened up.</p>}

        <div className="label label--row">
          <span>Length</span>
          <span className="label__v">{seconds} s</span>
        </div>
        <input
          className="range"
          type="range"
          min={1}
          max={10}
          step={1}
          value={seconds}
          aria-label="Length in seconds"
          style={{ ["--fill" as string]: `${((seconds - 1) / 9) * 100}%` }}
          onChange={(e) => setSeconds(Number(e.target.value))}
        />
        <div className="range__ticks" aria-hidden="true"><span>1 s</span><span>5 s</span><span>10 s</span></div>
        {seconds > 5 && <p className="note">Past 5 seconds the model can start repeating itself, and it needs much more memory.</p>}

        <div className="panel__foot">
        <div className="row seedrow">
          <label className="check" title="Keep the same seed to redo a clip with small changes">
            <input type="checkbox" checked={lockSeed} onChange={(e) => setLockSeed(e.target.checked)} /> Keep seed
          </label>
          <input className="input input--seed mono" aria-label="Seed" value={seed} inputMode="numeric"
            onChange={(e) => { const n = parseInt(e.target.value, 10); if (!Number.isNaN(n)) { setSeed(n); setLockSeed(true); } }} />
          <button className="link" onClick={() => setSeed(randomSeed())} title="New random seed">New</button>
        </div>
        <button className={`btn btn--go${busy ? " is-busy" : ""}`} disabled={!ready || busy || failed} onClick={create}>
          Create clip
          <kbd>Ctrl ↵</kbd>
        </button>
        <button className="btn btn--ghost" disabled={!ready || busy || failed} onClick={variations} title="Four takes of this prompt with different seeds">
          4 variations
        </button>
        {queued > 0 && <p className="hint">{queued} {queued === 1 ? "clip" : "clips"} waiting in line</p>}
        {error && <p className="err" role="alert">{error}</p>}
        {!ready && <p className="hint">Waiting for the engine to start…</p>}
        {ready && worker?.worker === "starting" && <p className="hint">Warming up the GPU. You can queue clips now.</p>}
        {failed && <p className="err" role="alert">The engine could not start: {worker?.error ?? "unknown error"}</p>}
        </div>
      </aside>
    </div>
  );
}

function Stage({ job, stopping, onCancel, box, setBox, onRetry, onEditPrompt, logOpen, setLogOpen }: {
  job?: Job; stopping: boolean; onCancel: (id: string) => void; box: Box | null; setBox: (b: Box) => void;
  onRetry: (j: Job, req?: JobRequest) => void; onEditPrompt: (j: Job) => void; logOpen: boolean; setLogOpen: (o: boolean) => void;
}) {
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
        <video key={job.id} src={outputUrl(job.output)} autoPlay loop muted playsInline controls={!box} />
        {box && <BoxPicker box={box} setBox={setBox} />}
      </div>
    );
  }
  if (job.status === "running" || job.status === "queued") {
    const pct = job.total_steps ? Math.round((100 * (job.step ?? 0)) / job.total_steps) : 0;
    const label = stopping
      ? "Stopping…"
      : job.status === "queued"
        ? "Waiting in line"
        : job.stage === "generating" && job.total_steps
          ? `Making frames, step ${job.step ?? 0} of ${job.total_steps}`
          : stageLabel(job.stage ?? (job.total_steps ? "generating" : null));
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
            <button className="link" disabled={stopping} onClick={() => onCancel(job.id)}>{stopping ? "Stopping" : "Stop"}</button>
          </div>
          <div className={`bar${pct === 0 && !stopping ? " bar--wait" : ""}`}><i style={{ width: `${Math.max(pct, 3)}%` }} /></div>
        </div>
      </div>
    );
  }
  if (job.status === "cancelled") {
    return (
      <div className="screen screen--empty">
        <p>Stopped.</p>
        <div className="row"><button className="btn btn--ghost" onClick={() => onRetry(job)}>Run again</button></div>
      </div>
    );
  }
  const why = explainError(job);
  return (
    <div className="screen screen--empty">
      <p>That one didn't work. {why.reason}</p>
      <div className="row">
        {why.fixes.map((f) => (
          <button key={f.label} className="btn btn--ghost" onClick={() => onRetry(job, f.request)}>{f.label}</button>
        ))}
        <button className="btn btn--ghost" onClick={() => onRetry(job)}>Retry</button>
        <button className="btn btn--ghost" onClick={() => onEditPrompt(job)}>Edit prompt</button>
        {(job.log_tail?.length ?? 0) > 0 && (
          <button className="link" onClick={() => setLogOpen(!logOpen)}>{logOpen ? "Hide details" : "Details"}</button>
        )}
      </div>
      {logOpen && <pre className="logtail mono">{(job.log_tail ?? []).join("\n")}</pre>}
    </div>
  );
}

function Versions({ job, all, onPick }: { job: Job; all: Job[]; onPick: (id: string) => void }) {
  const list = projectVersions(job, all).filter((v) => v.job.status === "done" || v.job.id === job.id);
  if (list.length < 2) return null;
  return (
    <div className="versions" aria-label="Versions of this video">
      {list.map((v) => (
        <button
          key={v.job.id}
          className={`ver${v.job.id === job.id ? " is-on" : ""}`}
          onClick={() => onPick(v.job.id)}
          title={v.change ?? "First version"}
        >
          <b>v{v.n}</b>
          <span>{v.change ?? "original"}</span>
        </button>
      ))}
    </div>
  );
}

/** Drag on the video to mark the area an Add or Remove edit may change. */
function BoxPicker({ box, setBox }: { box: Box; setBox: (b: Box) => void }) {
  const layer = useRef<HTMLDivElement>(null);
  const [rect, setRect] = useState<{ l: number; t: number; w: number; h: number } | null>(null);
  const drag = useRef<{ x: number; y: number } | null>(null);

  // Match the area the video actually covers inside the black frame (object-fit: contain).
  useLayoutEffect(() => {
    const el = layer.current?.parentElement;
    const video = el?.querySelector("video");
    if (!el || !video) return;
    const place = () => {
      const W = el.clientWidth, H = el.clientHeight;
      const a = video.videoWidth && video.videoHeight ? video.videoWidth / video.videoHeight : 16 / 9;
      const w = Math.min(W, H * a), h = w / a;
      setRect({ l: (W - w) / 2, t: (H - h) / 2, w, h });
    };
    place();
    video.addEventListener("loadedmetadata", place);
    const ro = new ResizeObserver(place);
    ro.observe(el);
    return () => {
      video.removeEventListener("loadedmetadata", place);
      ro.disconnect();
    };
  }, []);

  const at = (e: React.PointerEvent) => {
    const r = layer.current!.getBoundingClientRect();
    return { x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)) };
  };

  return (
    <div
      ref={layer}
      className="boxpick"
      style={rect ? { left: rect.l, top: rect.t, width: rect.w, height: rect.h } : { inset: 0 }}
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        drag.current = at(e);
      }}
      onPointerMove={(e) => {
        if (!drag.current) return;
        const p = at(e), s = drag.current;
        const w = Math.abs(p.x - s.x), h = Math.abs(p.y - s.y);
        if (w > 0.02 && h > 0.02) setBox({ x: Math.min(p.x, s.x), y: Math.min(p.y, s.y), w, h });
      }}
      onPointerUp={() => (drag.current = null)}
    >
      <div className="boxpick__shade" style={{ clipPath: `polygon(0 0,100% 0,100% 100%,0 100%,0 ${box.y * 100}%,${box.x * 100}% ${box.y * 100}%,${box.x * 100}% ${(box.y + box.h) * 100}%,${(box.x + box.w) * 100}% ${(box.y + box.h) * 100}%,${(box.x + box.w) * 100}% ${box.y * 100}%,0 ${box.y * 100}%)` }} />
      <div className="boxpick__box" style={{ left: `${box.x * 100}%`, top: `${box.y * 100}%`, width: `${box.w * 100}%`, height: `${box.h * 100}%` }}>
        <span>This area changes</span>
      </div>
    </div>
  );
}
