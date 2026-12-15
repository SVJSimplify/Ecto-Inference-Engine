import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api, explainError, outputUrl, randomSeed, uploadInput, runsFastStyles, stageLabel, type Job, type JobRequest, type Profile, type Style, type VideoModel, type WorkerStatus } from "../engine";
import { ClipActions, ClipThumb, STYLE_NAMES, took, isSharpen } from "../components/Clip";
import { Seg } from "../components/Seg";
import { EditPanel, clipFps, clipSeconds, needsBox, needsPaint, type Box, type Kind } from "../components/EditPanel";
import { useBeta } from "../beta";
import { RegionPainter, type Region, type Tool } from "../components/RegionPainter";
import { projectVersions, recordVersion } from "../versions";
import { Mark } from "../components/TitleBar";
import { Media } from "../components/Media";
import { pendingImages } from "../relay";
import { target } from "../kaggleLink";
import { Icon, type IconName } from "../components/Icon";

const STYLES: { id: Style; hint: string; t4: string; icon: IconName }[] = [
  { id: "draft", hint: "Quick look. Sharpen the one you like.", t4: "~15 s", icon: "feather" },
  { id: "lightning", hint: "Fastest. Less detail.", t4: "~14 s", icon: "bolt" },
  { id: "fastwan", hint: "Clean and natural. The usual pick.", t4: "~30 s", icon: "leaf" },
  { id: "quality", hint: "Most detail. Slow.", t4: "~3 min", icon: "gem" },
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
const LONG_CHUNK_S = 5;
const fmtLong = (s: number) => (s >= 60 ? `${Math.floor(s / 60)} min${s % 60 ? ` ${s % 60} s` : ""}` : `${s} s`);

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
/** "wan2.2-a14b" -> "Wan 2.2 A14B", from the catalog's first alias. */
const MODEL_NAMES: Record<string, string> = {
  "wan2.2-5b": "Wan 2.2 5B", "wan2.2-a14b": "Wan 2.2 A14B", ltx: "LTX-Video", "cogvideox-2b": "CogVideoX 2B",
  "hunyuan1.5": "HunyuanVideo 1.5", "kandinsky5-lite": "Kandinsky 5 Lite", "ltx-2.5": "LTX 2.5",
};
export const modelName = (m: VideoModel) => MODEL_NAMES[m.id] ?? m.repo.split("/").pop()!.replace(/-Diffusers$/, "");
const IDEA_TAGS = ["Landscape", "Wildlife", "Cinematic"];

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
  const [models, setModels] = useState<VideoModel[]>([]);
  const [model, setModel] = useState("");
  const fastOk = runsFastStyles(model);
  const runStyle: Style = fastOk ? style : "quality";
  const picked = models.find((m) => m.id === model);
  const [size, setSize] = useState<string>("480p");
  const [shape, setShape] = useState<Shape>("wide");
  const [seconds, setSeconds] = useState(2);
  const beta = useBeta();
  const [longPick, setLongMode] = useState(false);
  const longMode = beta && longPick;
  const [longSeconds, setLongSeconds] = useState(60);
  const [storyboard, setStoryboard] = useState("");
  const chunkCount = Math.ceil(longSeconds / LONG_CHUNK_S);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [stopping, setStopping] = useState<Set<string>>(new Set());
  const [seed, setSeed] = useState<number>(randomSeed);
  const [lockSeed, setLockSeed] = useState(false);
  const [picturePick, setPicture] = useState<File | null>(null);
  const picture = beta ? picturePick : null;
  const pictureUrl = useMemo(() => (picture ? URL.createObjectURL(picture) : ""), [picture]);
  const [soundPick, setSound] = useState(false);
  const sound = beta && soundPick;
  const [smooth, setSmooth] = useState(false);
  const [logOpen, setLogOpen] = useState(false);
  const queued = jobs.filter((j) => j.status === "queued").length;
  const failed = worker?.worker === "failed";
  const [kindPick, setKind] = useState<Kind>("areas");
  const kind: Kind = !beta && kindPick === "areas" ? "look" : kindPick;
  const [regions, setRegions] = useState<Region[]>([]);
  const [tool, setTool] = useState<Tool>("lasso");
  const [activeRegion, setActiveRegion] = useState<number | null>(null);
  const [area, setArea] = useState<Box>({ x: 0.3, y: 0.3, w: 0.4, h: 0.4 });
  const box = useRef<HTMLTextAreaElement>(null);
  const onT4 = /T4/i.test(profile?.gpu ?? "");

  const active = jobs.find((j) => j.status === "running") ?? jobs.find((j) => j.status === "queued");
  const done = useMemo(() => jobs.filter((j) => j.status === "done" && j.output), [jobs]);
  const shown = active ?? jobs.find((j) => j.id === selected) ?? done[0];

  useEffect(() => {
    if (active) setSelected(active.id);
  }, [active?.id]);

  useEffect(() => {
    if (ready) api.models().then(setModels);
  }, [ready]);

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

  /** A long clip runs as 5-second chunks. Wan 1.3B continues clips with its VACE edition; bigger models use their start image. */
  const lengthRequest = (): Partial<JobRequest> =>
    longMode
      ? {
          seconds: LONG_CHUNK_S,
          long: longSeconds,
          ...(storyboard.trim() ? { chunk_prompts: storyboard.trim() } : {}),
          ...(fastOk ? { preset: "vace" as Style } : {}),
        }
      : { seconds };

  const create = () => {
    const text = prompt.trim();
    if (!text) {
      setError("Describe your clip first: type what you want to see.");
      box.current?.classList.remove("shake");
      void box.current?.offsetWidth;
      box.current?.classList.add("shake");
      return box.current?.focus();
    }
    const req: JobRequest = { prompt: text, preset: runStyle, ...shapeRequest(shape, size), seed, ...(model && !(longMode && fastOk) ? { model } : {}), ...lengthRequest(), ...extras() };
    void withPicture(req).then((r) => r && submit(r)).then((ok) => {
      if (ok && !lockSeed) setSeed(randomSeed());
    });
  };

  /** Sound and smoother motion, made with the clip. */
  const extras = (): Partial<JobRequest> => ({ ...(sound ? { audio: "mmaudio" as const } : {}), ...(smooth ? { interpolate: 2 } : {}) });

  /** Image-to-video: the picture becomes the first frame (Wan 1.3B uses its VACE edition for that). */
  const withPicture = async (req: JobRequest): Promise<JobRequest | null> => {
    if (!picture) return req;
    const base = { ...req, ...(fastOk ? { preset: "vace" as Style } : {}) };
    if (target() === "kaggle") {
      const ref = `img-${Date.now()}`;
      pendingImages.set(ref, picture);
      return { ...base, image_ref: ref };
    }
    try {
      return { ...base, image: await uploadInput(picture) };
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return null;
    }
  };

  /** Four takes of the same prompt with different seeds; they wait in line and land in the Library. */
  const variations = async () => {
    const text = prompt.trim();
    if (!text) return create();
    for (let i = 0; i < 4; i++) {
      const r = await withPicture({ prompt: text, preset: runStyle, ...shapeRequest(shape, size), seed: randomSeed(), ...(model && !(longMode && fastOk) ? { model } : {}), ...lengthRequest(), ...extras() });
      const ok = r ? await submit(r) : false;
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
          paint={needsPaint(kind) && shown?.status === "done" ? { regions, setRegions, tool, active: activeRegion, setActive: setActiveRegion } : null}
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
            <div className="stage__head">
              <p className="stage__prompt">{shown.request.prompt}</p>
              <div className="meta">
                <span className="tag tag--accent">{isSharpen(shown) ? "Sharpened" : STYLE_NAMES[shown.request.preset ?? ""] ?? "Custom"}</span>
                {shown.request.size && <span className="tag">{shown.request.size}</span>}
                {shown.request.long ? <span className="tag">{fmtLong(shown.request.long)}</span> : shown.request.seconds && <span className="tag">{shown.request.seconds} s</span>}
                <span className="tag"><Icon name="clock" size={12} />made in {took(shown)}</span>
              </div>
            </div>
            <Versions job={shown} all={jobs} onPick={setSelected} />
            <EditPanel job={shown} kind={kind} setKind={setKind} box={area} onEdit={(req, change) => void submit(req, change)}
              regions={regions} setRegions={setRegions} tool={tool} setTool={setTool} active={activeRegion} setActive={setActiveRegion} />
            <ClipActions job={shown} onSubmit={(r, label) => void submit(r, label)} />
          </div>
        )}
        {done.length > 0 && (
          <>
          <div className="section-h"><span>Recent</span><span className="section-h__n">{done.length}</span></div>
          <div className="strip" aria-label="Recent clips">
            {done.slice(0, 12).map((j, i) => (
              <ClipThumb key={j.id} index={i} job={j} active={shown?.id === j.id} onClick={() => setSelected(j.id)} />
            ))}
          </div>
          </>
        )}
      </section>

      <aside className="panel" aria-label="New clip">
        <div className="panel__head">
          <h2>New clip</h2>
          {onT4 && <span className="badge" title="Times shown are for this GPU"><Icon name="chip" size={12} />{profile?.gpus && profile.gpus > 1 ? `${profile.gpus}× T4` : "T4"}</span>}
        </div>

        <div className={`composer${prompt ? " has-text" : ""}`}>
          <label className="sr" htmlFor="prompt">Describe your clip</label>
          <textarea
            id="prompt"
            ref={box}
            value={prompt}
            placeholder="Describe a scene: the subject, the place, the light, the camera…"
            onChange={(e) => {
              setPrompt(e.target.value);
              if (error) setError("");
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) create();
            }}
          />
          <div className="composer__foot">
            <span>{prompt.trim() ? `${prompt.trim().split(/\s+/).length} words` : "Tip: name the camera move"}</span>
            {prompt && <button className="link link--muted" onClick={() => setPrompt("")}>Clear</button>}
          </div>
        </div>
        {!prompt && (
          <div className="ideas" aria-label="Ideas">
            {IDEAS.map((i, n) => (
              <button key={i} className="idea" onClick={() => setPrompt(i)}>
                <b>{IDEA_TAGS[n]}</b>
                <span>{i}</span>
              </button>
            ))}
          </div>
        )}

        <label className="label" htmlFor="model">Model</label>
        <div className="modelpick">
          <Icon name="layers" size={15} />
          <select id="model" value={model} onChange={(e) => setModel(e.target.value)}>
            <option value="">Wan 2.1 1.3B (default)</option>
            {models.filter((m) => !/wan.*1\.3b/i.test(m.id)).map((m) => (
              <option key={m.id} value={m.id}>
                {modelName(m)}{m.downloaded ? "  ·  downloaded" : ""}
              </option>
            ))}
          </select>
          <Icon name="chevron" size={14} className="modelpick__chev" />
        </div>
        {picked && (
          <p className="hint model__hint">
            {picked.downloaded ? "On this computer." : "Downloads on first use."} Needs about {picked.min_vram_gb} GB of graphics memory
            {picked.t4 === "too_big" ? ", more than one T4 has." : "."}
            {!fastOk && " Uses Best quality: the faster styles are built for Wan 2.1 1.3B."}
            {picked.licence_accept && " Its licence must be accepted on Hugging Face first."}
          </p>
        )}

        <span className="label">Quality</span>
        <div className="styles" role="radiogroup" aria-label="Style">
          {STYLES.map((s) => (
            <button
              key={s.id}
              role="radio"
              aria-checked={runStyle === s.id}
              className="style"
              title={fastOk || s.id === "quality" ? s.hint : "Built for Wan 2.1 1.3B"}
              disabled={!fastOk && s.id !== "quality"}
              onClick={() => setStyle(s.id)}
            >
              <span className="style__top">
                <span className="style__ico"><Icon name={s.icon} size={15} /></span>
                {onT4 && <span className="style__t">{s.t4}</span>}
              </span>
              <span className="style__n">{STYLE_NAMES[s.id]}</span>
              <span className="style__h">{s.hint}</span>
            </button>
          ))}
        </div>

        <span className="label">Shape</span>
        <div className="shapes" role="radiogroup" aria-label="Shape">
          {SHAPES.map((o) => (
            <button key={o.value} role="radio" aria-checked={shape === o.value} className="shape" title={o.title} onClick={() => setShape(o.value)}>
              <i className={`shape__g shape__g--${o.value}`} aria-hidden="true" />
              <span>{o.label}</span>
              <small>{o.value === "wide" ? "16:9" : o.value === "tall" ? "9:16" : "1:1"}</small>
            </button>
          ))}
        </div>

        <span className="label">Resolution</span>
        <Seg label="Size" value={size} options={SIZES.map((v) => ({ value: v, label: v }))} onChange={setSize} />
        {(size === "720p" || size === "1080p") && <p className="note"><Icon name="info" size={13} />Bigger sizes take a lot longer. 1080p is made at 540p and sharpened up.</p>}

        <div className="label label--row">
          <span>Length</span>
          <span className="label__v">{longMode ? fmtLong(longSeconds) : `${seconds} s`}</span>
        </div>
        {beta && <Seg label="Clip length" value={longMode ? "long" : "short"}
          options={[{ value: "short", label: "Short (up to 10 s)" }, { value: "long", label: "Long (up to 2 min) · beta" }]}
          onChange={(v) => setLongMode(v === "long")} />}
        {!longMode ? (
          <>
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
            {seconds > 5 && <p className="note"><Icon name="info" size={13} />Past 5 seconds the model can start repeating itself, and it needs much more memory. {beta ? "For longer clips, pick Long." : "Join clips in Story for a longer video."}</p>}
          </>
        ) : (
          <>
            <input
              className="range"
              type="range"
              min={15}
              max={120}
              step={15}
              value={longSeconds}
              aria-label="Long clip length in seconds"
              style={{ ["--fill" as string]: `${((longSeconds - 15) / 105) * 100}%` }}
              onChange={(e) => setLongSeconds(Number(e.target.value))}
            />
            <div className="range__ticks" aria-hidden="true"><span>15 s</span><span>1 min</span><span>2 min</span></div>
            <label className="label" htmlFor="storyboard">Storyboard <span className="label__v">optional, one line per {LONG_CHUNK_S} s</span></label>
            <textarea
              id="storyboard"
              className="storyboard"
              rows={Math.min(6, Math.max(3, storyboard.split("\n").length))}
              value={storyboard}
              placeholder={"The fox wakes up in the snow\nIt trots to the frozen river\nIt jumps onto the ice"}
              onChange={(e) => setStoryboard(e.target.value)}
            />
            <p className="note"><Icon name="info" size={13} />Made as {chunkCount} parts of {LONG_CHUNK_S} s. Each part plays here as soon as it is done. {fastOk ? "Uses the Edit style on Wan 1.3B." : ""}</p>
          </>
        )}

        <details className="adv" open={Boolean(picture) || undefined}>
          <summary>
            <Icon name="chevron" size={13} className="adv__chev" />
            {beta ? "Start picture, sound and motion" : "Motion"}
            <span className="adv__v">{[picture && "picture", sound && "sound", smooth && "smooth"].filter(Boolean).join(", ") || "off"}</span>
          </summary>
          {beta && <div className="row startpic">
            {picture ? (
              <>
                <img className="startpic__img" src={pictureUrl} alt="Start picture" />
                <span className="hint">The clip starts from this picture.</span>
                <button className="btn btn--ghost" onClick={() => setPicture(null)}><Icon name="x" size={13} />Remove</button>
              </>
            ) : (
              <label className="btn btn--ghost">
                <Icon name="image" size={14} />Start from a picture
                <input type="file" accept="image/png,image/jpeg,image/webp" hidden
                  onChange={(e) => setPicture(e.target.files?.[0] ?? null)} />
              </label>
            )}
          </div>}
          <div className="row">
            {beta && <label className="toggle" title="A soundtrack made from the prompt (MMAudio weights: non-commercial use only)">
              <input type="checkbox" checked={sound} onChange={(e) => setSound(e.target.checked)} />
              <i aria-hidden="true" />
              Sound
            </label>}
            <label className="toggle" title="Twice the frames for smoother motion">
              <input type="checkbox" checked={smooth} onChange={(e) => setSmooth(e.target.checked)} />
              <i aria-hidden="true" />
              Smoother motion
            </label>
          </div>
        </details>

        <details className="adv">
          <summary>
            <Icon name="chevron" size={13} className="adv__chev" />
            Seed
            <span className="adv__v mono">{lockSeed ? <><Icon name="lock" size={11} />{seed}</> : "random"}</span>
          </summary>
          <div className="row seedrow">
            <input className="input input--seed mono" aria-label="Seed" value={seed} inputMode="numeric"
              onChange={(e) => { const n = parseInt(e.target.value, 10); if (!Number.isNaN(n)) { setSeed(n); setLockSeed(true); } }} />
            <button className="iconbtn" onClick={() => setSeed(randomSeed())} title="New random seed" aria-label="New random seed"><Icon name="dice" size={15} /></button>
            <label className="toggle" title="Keep the same seed to redo a clip with small changes">
              <input type="checkbox" checked={lockSeed} onChange={(e) => setLockSeed(e.target.checked)} />
              <i aria-hidden="true" />
              Keep seed
            </label>
          </div>
        </details>

        <div className="panel__foot">
          <div className="summary" aria-live="polite">
            <span>{picked ? modelName(picked) : "Wan 1.3B"}</span><i /><span>{STYLE_NAMES[runStyle]}</span><i /><span>{size}</span><i /><span>{SHAPES.find((x) => x.value === shape)!.label}</span><i /><span>{longMode ? fmtLong(longSeconds) : `${seconds} s`}</span>
            {onT4 && fastOk && <><i /><span className="summary__t">{STYLES.find((x) => x.id === runStyle)!.t4}</span></>}
          </div>
          <div className="go">
            <button className={`btn btn--go${busy ? " is-busy" : ""}`} disabled={!ready || busy || failed} onClick={create}>
              <Icon name="create" size={16} />
              Create clip
              <kbd>Ctrl ↵</kbd>
            </button>
            <button className="btn btn--ghost btn--x4" disabled={!ready || busy || failed} onClick={variations} title="Four takes of this prompt with different seeds" aria-label="4 variations">
              <Icon name="grid4" size={15} />×4
            </button>
          </div>
          {queued > 0 && <p className="hint"><span className="dot dot--wait" />{queued} {queued === 1 ? "clip" : "clips"} waiting in line</p>}
          {error && <p className="err" role="alert">{error}</p>}
          {!ready && <p className="hint"><span className="dot dot--wait" />Waiting for the engine to start…</p>}
          {ready && worker?.worker === "starting" && <p className="hint"><span className="dot dot--wait" />Warming up the GPU. You can queue clips now.</p>}
          {failed && <p className="err" role="alert">The engine could not start: {worker?.error ?? "unknown error"}</p>}
        </div>
      </aside>
    </div>
  );
}

type Paint = { regions: Region[]; setRegions: (r: Region[]) => void; tool: Tool; active: number | null; setActive: (id: number | null) => void };

function Stage({ job, stopping, onCancel, box, setBox, paint, onRetry, onEditPrompt, logOpen, setLogOpen }: {
  job?: Job; stopping: boolean; onCancel: (id: string) => void; box: Box | null; setBox: (b: Box) => void; paint: Paint | null;
  onRetry: (j: Job, req?: JobRequest) => void; onEditPrompt: (j: Job) => void; logOpen: boolean; setLogOpen: (o: boolean) => void;
}) {
  if (!job) {
    return (
      <div className="screen screen--empty screen--hero">
        <div className="hero__glow" aria-hidden="true" />
        <Mark size={40} />
        <h1 className="hero__t">What should we film?</h1>
        <p className="hint">Describe a scene on the right and press Create. Your clip plays here.</p>
        <ol className="hero__steps" aria-label="How it works">
          <li><b>1</b>Describe</li>
          <li><b>2</b>Pick quality</li>
          <li><b>3</b>Create</li>
        </ol>
      </div>
    );
  }
  if (job.status === "done" && job.output) {
    return (
      <div className="screen">
        <Media key={job.id} job={job} autoPlay={!paint} loop muted playsInline controls={!box && !paint} />
        {!box && !paint && <span className="screen__chip"><Icon name="check" size={12} />Ready</span>}
        {box && <BoxPicker box={box} setBox={setBox} />}
        {paint && (
          <RegionPainter key={job.id} {...paint} fps={clipFps(job)}
            frames={Math.max(1, Math.round(clipSeconds(job) * clipFps(job)))} />
        )}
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
        {!!job.chunks?.length && (
          <div className="chunks" aria-label="Finished parts">
            {job.chunks.map((c, i) => (
              <video key={c} className="chunks__v" src={outputUrl(c)} muted loop playsInline autoPlay={i === job.chunks!.length - 1}
                title={`Part ${i + 1}`} onMouseEnter={(e) => void e.currentTarget.play()} />
            ))}
          </div>
        )}
        <div className="live">
          <div className="live__row">
            <span className="live__l"><span className="dot dot--live" />{label}</span>
            <span className="live__r">
              {pct > 0 && <b className="mono">{pct}%</b>}
              <button className="btn btn--ghost btn--xs" disabled={stopping} onClick={() => onCancel(job.id)}><Icon name="stop" size={12} />{stopping ? "Stopping" : "Stop"}</button>
            </span>
          </div>
          <div className={`bar${pct === 0 && !stopping ? " bar--wait" : ""}`}><i style={{ width: `${Math.max(pct, 3)}%` }} /></div>
          <p className="live__p">{job.request.prompt}</p>
        </div>
      </div>
    );
  }
  if (job.status === "cancelled") {
    return (
      <div className="screen screen--empty">
        <span className="screen__ico"><Icon name="stop" size={18} /></span>
        <p className="screen__t">Stopped</p>
        <div className="row"><button className="btn btn--ghost" onClick={() => onRetry(job)}>Run again</button></div>
      </div>
    );
  }
  const why = explainError(job);
  return (
    <div className="screen screen--empty">
      <span className="screen__ico screen__ico--bad"><Icon name="alert" size={20} /></span>
      <p className="screen__t">That one didn't work</p>
      <p className="hint">{why.reason}</p>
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
