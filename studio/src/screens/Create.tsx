import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api, explainError, metricsOf, outputUrl, randomSeed, uploadInput, runsFastStyles, stageLabel, type Job, type JobRequest, type Profile, type Style, type VideoModel, type WorkerStatus } from "../engine";
import { ClipActions, ClipThumb, STYLE_NAMES, took, isSharpen } from "../components/Clip";
import { Seg } from "../components/Seg";
import { EditPanel, clipFps, clipSeconds, needsBox, needsPaint, type Box, type Kind } from "../components/EditPanel";
import { useBeta } from "../beta";
import { RegionPainter, type Region, type Tool } from "../components/RegionPainter";
import { projectVersions, recordVersion, versionInfo } from "../versions";
import { Mark } from "../components/TitleBar";
import { Media } from "../components/Media";
import { pendingImages } from "../relay";
import { target } from "../kaggleLink";
import { Icon } from "../components/Icon";
import { SHAPES, SIZES, shapeRequest, sizeLabel, type Shape } from "../logic/geometry";
import { activeJob, selectAfterSubmit, shownJob } from "../logic/selection";
import { takeLabels } from "../logic/takes";
import type { ConnectionView } from "../logic/connection";

const STYLES: { id: Style; hint: string }[] = [
  { id: "draft", hint: "Quick look. Sharpen the one you like later." },
  { id: "lightning", hint: "Fastest. Less detail." },
  { id: "fastwan", hint: "Clean and natural. The usual pick." },
  { id: "quality", hint: "Most detail. Slowest." },
];

const LONG_CHUNK_S = 5;
const fmtLong = (s: number) => (s >= 60 ? `${Math.floor(s / 60)} min${s % 60 ? ` ${s % 60} s` : ""}` : `${s} s`);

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

type Mode = "create" | "edit" | "finish";
const MODES: { id: Mode; label: string }[] = [
  { id: "create", label: "Create" },
  { id: "edit", label: "Edit" },
  { id: "finish", label: "Finish" },
];

/** Distinct random seeds for ×4 takes. */
function seeds(n: number): number[] {
  const out = new Set<number>();
  while (out.size < n) out.add(randomSeed());
  return [...out];
}

/** The real frame of a finished clip, from its metrics, when the engine reported it. */
function actualFrame(job: Job): string | null {
  const m = metricsOf(job) as { width?: number; height?: number; frames?: number; fps?: number };
  return m.width && m.height ? `${m.width} × ${m.height}` : null;
}

interface Props {
  jobs: Job[];
  profile: Profile | null;
  conn: ConnectionView;
  worker?: WorkerStatus | null;
  onSubmit: (r: JobRequest) => Promise<Job | null>;
  onCancel: (id: string) => void;
  onFix: (fix: string) => void;
  editing: Job | null;
  setEditing: (j: Job | null) => void;
  prompt: string;
  setPrompt: (p: string) => void;
}

export function Create({ jobs, profile, conn, worker, onSubmit, onCancel, onFix, editing, setEditing, prompt, setPrompt }: Props) {
  const [mode, setMode] = useState<Mode>("create");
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
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const inFlight = useRef(false);
  const [stopping, setStopping] = useState<Set<string>>(new Set());
  const [seed, setSeed] = useState<number>(randomSeed);
  const [lockSeed, setLockSeed] = useState(false);
  const [picturePick, setPicture] = useState<File | null>(null);
  const picture = beta ? picturePick : null;
  const pictureUrl = useMemo(() => (picture ? URL.createObjectURL(picture) : ""), [picture]);
  useEffect(() => () => { if (pictureUrl) URL.revokeObjectURL(pictureUrl); }, [pictureUrl]);
  const [soundPick, setSound] = useState(false);
  const sound = beta && soundPick;
  const [smooth, setSmooth] = useState(false);
  const [logOpen, setLogOpen] = useState(false);
  const failed = worker?.worker === "failed";
  // No edit tool is chosen until the person picks one, so no mask or box covers the video before that.
  const [kindPick, setKind] = useState<Kind | null>(null);
  const kind: Kind | null = !beta && kindPick === "areas" ? null : kindPick;
  const [regions, setRegions] = useState<Region[]>([]);
  const [tool, setTool] = useState<Tool>("lasso");
  const [activeRegion, setActiveRegion] = useState<number | null>(null);
  const [area, setArea] = useState<Box>({ x: 0.3, y: 0.3, w: 0.4, h: 0.4 });
  const box = useRef<HTMLTextAreaElement>(null);
  const multiGpu = (profile?.gpus ?? 1) > 1;

  const live = useMemo(() => jobs.filter((j) => j.status === "running" || j.status === "queued").reverse(), [jobs]);
  const done = useMemo(() => jobs.filter((j) => j.status === "done" && j.output), [jobs]);
  const shown = shownJob(jobs, selected);
  const running = activeJob(jobs);
  const names = useMemo(() => takeLabels(jobs, versionInfo), [jobs]);
  const canSubmit = conn.canSubmit && !failed;

  useEffect(() => {
    if (conn.canSubmit) api.models().then(setModels).catch(() => {});
  }, [conn.canSubmit]);

  // A stop is over once the clip is no longer running (stopped, finished or failed).
  useEffect(() => {
    setStopping((s) => {
      const left = new Set([...s].filter((id) => ["running", "queued"].includes(jobs.find((j) => j.id === id)?.status ?? "")));
      return left.size === s.size ? s : left;
    });
  }, [jobs]);

  // Marks belong to one clip: a different clip starts with none.
  useEffect(() => {
    setRegions([]);
    setActiveRegion(null);
    setArea({ x: 0.3, y: 0.3, w: 0.4, h: 0.4 });
  }, [shown?.id]);

  // "Edit" from the Library: show that clip here, in Edit.
  useEffect(() => {
    if (!editing) return;
    setSelected(editing.id);
    setMode("edit");
    setEditing(null);
  }, [editing]);

  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(() => setNotice(""), 4000);
    return () => clearTimeout(t);
  }, [notice]);

  /** Sends one job. Returns its id, or null when it was refused. Never retries by itself. */
  const send = async (req: JobRequest, change?: string): Promise<string | null> => {
    const job = await onSubmit({ preview: true, ...req });
    if (!job) return null;
    recordVersion(job.id, req.source_id ?? null, change);
    return job.id;
  };

  const guarded = async (run: () => Promise<void>) => {
    if (inFlight.current) return; // a double click sends one job
    inFlight.current = true;
    setBusy(true);
    setError("");
    try {
      await run();
    } finally {
      inFlight.current = false;
      setBusy(false);
    }
  };

  const submitEdit = (req: JobRequest, change?: string) =>
    void guarded(async () => {
      try {
        const id = await send(req, change);
        if (id) setNotice(`New version queued: ${change ?? "edit"}. It appears in the takes when done.`);
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      }
    });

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

  /** Sound and smoother motion, made with the clip. */
  const extras = (): Partial<JobRequest> => ({ ...(sound ? { audio: "mmaudio" as const } : {}), ...(smooth ? { interpolate: 2 } : {}) });

  /** Image-to-video: the picture becomes the first frame (Wan 1.3B uses its VACE edition for that). */
  const withPicture = async (req: JobRequest): Promise<JobRequest> => {
    if (!picture) return req;
    const base = { ...req, ...(fastOk ? { preset: "vace" as Style } : {}) };
    if (target() === "kaggle") {
      const ref = `img-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      pendingImages.set(ref, picture);
      return { ...base, image_ref: ref };
    }
    return { ...base, image: await uploadInput(picture) };
  };

  const baseRequest = (text: string, s: number): JobRequest => ({
    prompt: text, preset: runStyle, ...shapeRequest(shape, size), seed: s,
    ...(model && !(longMode && fastOk) ? { model } : {}), ...lengthRequest(), ...extras(),
  });

  const blank = () => {
    setError("Describe your clip first: type what you want to see.");
    box.current?.classList.remove("shake");
    void box.current?.offsetWidth;
    box.current?.classList.add("shake");
    box.current?.focus();
  };

  /** One click, one job. */
  const create = () => {
    const text = prompt.trim();
    if (!text) return blank();
    void guarded(async () => {
      try {
        const id = await send(await withPicture(baseRequest(text, seed)));
        if (id) {
          setSelected((cur) => selectAfterSubmit(jobs, cur, id));
          if (shown?.status === "done") setNotice("Clip queued. Your current clip stays on screen.");
          if (!lockSeed) setSeed(randomSeed());
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      }
    });
  };

  /** Four takes with four different seeds. A failure stops the rest and says how many were queued. */
  const variations = () => {
    const text = prompt.trim();
    if (!text) return blank();
    void guarded(async () => {
      let accepted = 0;
      let first: string | null = null;
      for (const s of seeds(4)) {
        try {
          const id = await send(await withPicture(baseRequest(text, s)));
          if (!id) break;
          first ??= id;
          accepted++;
        } catch (e) {
          setError(`${accepted} of 4 takes were queued. The rest were not sent: ${e instanceof Error ? e.message : String(e)}`);
          break;
        }
      }
      if (first) setSelected((cur) => selectAfterSubmit(jobs, cur, first!));
      if (accepted === 4) setNotice("4 takes queued with different seeds.");
    });
  };

  const retry = (j: Job, req?: JobRequest) => void guarded(async () => {
    try {
      const id = await send({ ...(req ?? j.request), source_id: undefined });
      if (id) setSelected(id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  });
  const editPrompt = (j: Job) => {
    setPrompt(j.request.prompt);
    setMode("create");
    box.current?.focus();
  };

  const isDone = shown?.status === "done" && !!shown.output;
  const overlayBox = mode === "edit" && isDone && kind !== null && needsBox(kind);
  const overlayPaint = mode === "edit" && isDone && kind !== null && needsPaint(kind);
  const lengthText = longMode ? fmtLong(longSeconds) : `${seconds} s`;
  const modelText = picked ? modelName(picked) : "Wan 2.1 1.3B";

  return (
    <div className="create">
      <section className="stage" aria-label="Clip">
        <Stage
          job={shown}
          box={overlayBox ? area : null}
          setBox={setArea}
          paint={overlayPaint ? { regions, setRegions, tool, active: activeRegion, setActive: setActiveRegion } : null}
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
        {shown && (
          <div className="facts">
            <div className="facts__top">
              <span className="facts__name">{names.get(shown.id) ?? "Clip"}</span>
              <p className="facts__prompt" title={shown.request.prompt}>{shown.request.prompt}</p>
            </div>
            <div className="facts__meta">
              <span className="tag tag--accent">{isSharpen(shown) ? "Sharpened" : STYLE_NAMES[shown.request.preset ?? ""] ?? "Custom"}</span>
              <span className="tag mono">{actualFrame(shown) ?? (shown.request.width && shown.request.height ? `${shown.request.width} × ${shown.request.height}` : shown.request.size ?? "Default size")}</span>
              {shown.request.long ? <span className="tag">{fmtLong(shown.request.long)}</span> : isDone ? <span className="tag mono">{clipSeconds(shown).toFixed(1)} s</span> : shown.request.seconds ? <span className="tag">{shown.request.seconds} s</span> : null}
              {isDone && took(shown) && <span className="tag"><Icon name="clock" size={12} />made in {took(shown)}</span>}
            </div>
            {isDone && <Versions job={shown} all={jobs} onPick={setSelected} />}
          </div>
        )}
        {live.length > 0 && (
          <div className="queue" aria-label="Queue">
            <div className="section-h"><span>Queue</span><span className="section-h__n">{live.length}</span></div>
            {live.map((j) => (
              <div key={j.id} className={`qrow${shown?.id === j.id ? " is-on" : ""}`}>
                <span className={`dot ${j.status === "running" ? "dot--live" : "dot--wait"}`} aria-hidden="true" />
                <span className="qrow__name">{names.get(j.id) ?? "Clip"}</span>
                <span className="qrow__p" title={j.request.prompt}>{j.request.prompt}</span>
                <span className="qrow__s">{stopping.has(j.id) ? "Stopping" : j.status === "queued" ? "Queued" : stageLabel(j.stage)}</span>
                {shown?.id !== j.id && <button className="btn btn--ghost btn--xs" onClick={() => setSelected(j.id)}>Show</button>}
                <button className="btn btn--ghost btn--xs btn--stop" disabled={stopping.has(j.id)}
                  onClick={() => { setStopping((s) => new Set(s).add(j.id)); onCancel(j.id); }}>
                  <Icon name="stop" size={12} />Stop
                </button>
              </div>
            ))}
          </div>
        )}
        {done.length > 0 && (
          <>
            <div className="section-h"><span>Takes</span><span className="section-h__n">{done.length}</span></div>
            <div className="strip" aria-label="Recent clips">
              {done.slice(0, 12).map((j, i) => (
                <ClipThumb key={j.id} index={i} job={j} label={names.get(j.id)} active={shown?.id === j.id} onClick={() => setSelected(j.id)} />
              ))}
            </div>
          </>
        )}
      </section>

      <aside className="panel" aria-label="Inspector">
        <div className="panel__head">
          <div className="modes" role="tablist" aria-label="Inspector">
            {MODES.map((m) => (
              <button key={m.id} role="tab" id={`mode-${m.id}`} aria-selected={mode === m.id} aria-controls="inspector-body" className="mode"
                onClick={() => setMode(m.id)}>
                {m.label}
              </button>
            ))}
          </div>
        </div>

        <div className="panel__body" id="inspector-body" role="tabpanel" aria-labelledby={`mode-${mode}`}>
          {mode === "create" && (
            <>
              <div className={`composer${prompt ? " has-text" : ""}`}>
                <label className="label" htmlFor="prompt">Prompt</label>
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
                    if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && canSubmit) create();
                  }}
                />
                <div className="composer__foot">
                  <span>{prompt.trim() ? `${prompt.trim().split(/\s+/).length} words` : "Tip: name the camera move"}</span>
                  {prompt && <button className="link link--muted" onClick={() => setPrompt("")}>Clear</button>}
                </div>
              </div>
              {!prompt && !shown && (
                <div className="ideas" aria-label="Ideas">
                  {IDEAS.map((i) => (
                    <button key={i} className="idea" onClick={() => setPrompt(i)}>{i}</button>
                  ))}
                </div>
              )}

              <label className="label" htmlFor="model">Model</label>
              <div className="modelpick">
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
                  {picked.downloaded ? "Downloaded on the destination." : "Downloads on first use."} Needs about {picked.min_vram_gb} GB of graphics memory
                  {picked.t4 === "too_big" ? ", more than one T4 has." : "."}
                  {!fastOk && " Only Best is available: the faster styles are built for Wan 2.1 1.3B."}
                  {picked.licence_accept && " Its licence must be accepted on Hugging Face first."}
                </p>
              )}

              <span className="label" id="quality-l">Quality</span>
              <div className="styles" role="radiogroup" aria-labelledby="quality-l">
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
                    {STYLE_NAMES[s.id]}
                  </button>
                ))}
              </div>
              <p className="hint hint--tight">{fastOk ? STYLES.find((s) => s.id === runStyle)!.hint : "This model makes Best quality only."}</p>

              <div className="pair">
                <div>
                  <span className="label" id="shape-l">Shape</span>
                  <Seg label="Shape" value={shape} options={SHAPES.map((o) => ({ value: o.value, label: o.label }))} onChange={setShape} />
                </div>
                <div>
                  <span className="label" id="size-l">Size</span>
                  <div className="modelpick modelpick--sm">
                    <select aria-labelledby="size-l" value={size} onChange={(e) => setSize(e.target.value)}>
                      {SIZES.map((v) => <option key={v} value={v}>{v}</option>)}
                    </select>
                    <Icon name="chevron" size={14} className="modelpick__chev" />
                  </div>
                </div>
              </div>
              <p className="hint hint--tight mono">{SHAPES.find((s) => s.value === shape)!.ratio} · {sizeLabel(shape, size)}{size === "1080p" ? " · made at half size, upscaled ×2" : ""}</p>

              <div className="label label--row">
                <span>Length</span>
                <span className="label__v">{lengthText}</span>
              </div>
              {beta && <Seg label="Clip length" value={longMode ? "long" : "short"}
                options={[{ value: "short", label: "Short" }, { value: "long", label: "Long · beta" }]}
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
                  {seconds > 5 && <p className="note"><Icon name="info" size={13} />Past 5 seconds the model can repeat itself and needs much more memory. {beta ? "For longer clips, pick Long." : "Join clips in Story for a longer video."}</p>}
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
                  <label className="label" htmlFor="storyboard">Storyboard <span className="label__v">optional, one line per {LONG_CHUNK_S} s</span></label>
                  <textarea
                    id="storyboard"
                    className="storyboard"
                    rows={Math.min(6, Math.max(3, storyboard.split("\n").length))}
                    value={storyboard}
                    placeholder={"The fox wakes up in the snow\nIt trots to the frozen river\nIt jumps onto the ice"}
                    onChange={(e) => setStoryboard(e.target.value)}
                  />
                  <p className="note"><Icon name="info" size={13} />Made as {chunkCount} parts of {LONG_CHUNK_S} s. Each part plays as soon as it is done. {fastOk ? "Uses the Edit style on Wan 1.3B." : ""}</p>
                </>
              )}

              <details className="adv" open={Boolean(picture) || undefined}>
                <summary>
                  <Icon name="chevron" size={13} className="adv__chev" />
                  Advanced
                  <span className="adv__v">{[picture && "picture", sound && "sound", smooth && "smooth", lockSeed && `seed ${seed}`].filter(Boolean).join(", ") || "off"}</span>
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
                  {beta && <label className="toggle">
                    <input type="checkbox" checked={sound} onChange={(e) => setSound(e.target.checked)} />
                    <i aria-hidden="true" />
                    Sound · beta
                  </label>}
                  <label className="toggle" title="Twice the frames for smoother motion">
                    <input type="checkbox" checked={smooth} onChange={(e) => setSmooth(e.target.checked)} />
                    <i aria-hidden="true" />
                    Smoother motion
                  </label>
                </div>
                {sound && <p className="note"><Icon name="info" size={13} />Sound uses MMAudio weights, licensed for non-commercial use only.</p>}
                <div className="row seedrow">
                  <label className="label label--inline" htmlFor="seed">Seed</label>
                  <input id="seed" className="input input--seed mono" value={seed} inputMode="numeric"
                    onChange={(e) => { const n = parseInt(e.target.value, 10); if (!Number.isNaN(n)) { setSeed(n); setLockSeed(true); } }} />
                  <button className="iconbtn" onClick={() => setSeed(randomSeed())} title="New random seed" aria-label="New random seed"><Icon name="dice" size={15} /></button>
                  <label className="toggle" title="Keep the same seed to redo a clip with small changes">
                    <input type="checkbox" checked={lockSeed} onChange={(e) => setLockSeed(e.target.checked)} />
                    <i aria-hidden="true" />
                    Keep seed
                  </label>
                </div>
              </details>
            </>
          )}

          {mode === "edit" && (isDone ? (
            <EditPanel key={shown!.id} job={shown!} kind={kind} setKind={setKind} box={area} onEdit={submitEdit}
              regions={regions} setRegions={setRegions} tool={tool} setTool={setTool} active={activeRegion} setActive={setActiveRegion} />
          ) : (
            <p className="hint">Pick a finished clip from the takes to edit a copy of it. The original stays as it is.</p>
          ))}

          {mode === "finish" && (isDone ? (
            <ClipActions key={shown!.id} job={shown!} onSubmit={(r, label) => submitEdit(r, label)} />
          ) : (
            <p className="hint">Pick a finished clip to sharpen, smooth, convert or save it.</p>
          ))}
        </div>

        <div className="panel__foot">
          {notice && <p className="hint" role="status">{notice}</p>}
          {error && <p className="err" role="alert">{error}</p>}
          {failed && <p className="err" role="alert">The engine could not start: {worker?.error ?? "unknown error"}</p>}
          {mode === "create" ? (
            <>
              <p className="summary" aria-live="polite">
                Next clip · {modelText} · {STYLE_NAMES[runStyle]} · {SHAPES.find((x) => x.value === shape)!.label} {size} · {lengthText}
                {multiGpu ? ` · ${profile?.gpus} GPUs` : ""}
              </p>
              {canSubmit ? (
                <div className="go">
                  <button className={`btn btn--go${busy ? " is-busy" : ""}`} disabled={busy} onClick={create}>
                    Generate clip
                    <kbd>Ctrl ↵</kbd>
                  </button>
                  <button className="btn btn--ghost btn--x4" disabled={busy} onClick={variations} title="Four takes of this prompt with four different seeds" aria-label="Generate 4 takes">
                    ×4
                  </button>
                </div>
              ) : (
                <>
                  <p className="hint"><span className={`dot dot--${conn.tone === "bad" ? "bad" : "wait"}`} />{conn.detail} Your prompt and settings are kept.</p>
                  {conn.fix && (
                    <div className="go">
                      <button className="btn btn--go" onClick={() => onFix(conn.fix!)}>{conn.fix}</button>
                    </div>
                  )}
                </>
              )}
              {canSubmit && worker?.worker === "starting" && <p className="hint"><span className="dot dot--wait" />Warming up the GPU. You can queue clips now.</p>}
            </>
          ) : running && shown?.id !== running.id ? (
            <button className="btn btn--ghost" onClick={() => setSelected(running.id)}>Follow the running clip</button>
          ) : null}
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
