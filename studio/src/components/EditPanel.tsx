// Work on one video: pick what to change, say how much, get a new version. Every edit starts from the
// version on screen. Colours/light redraw over it; Add/Remove change only the area you mark (VACE model);
// Longer continues it; Trim & speed cut and re-time it without any AI step.
import { useBeta } from "../beta";
import { useState } from "react";
import { metricsOf, type Job, type JobRequest } from "../engine";
import { Seg } from "./Seg";
import { Icon, type IconName } from "./Icon";
import { TOOLS, regionsJson, type Region, type RegionMode, type Tool } from "./RegionPainter";

const KIND_ICON: Record<Kind, IconName> = {
  areas: "target", look: "layers", light: "sharpen", camera: "play", remove: "x", add: "create", longer: "clock", trim: "edit", free: "feather",
};

export type Kind = "areas" | "look" | "light" | "camera" | "remove" | "add" | "longer" | "trim" | "free";
export type Box = { x: number; y: number; w: number; h: number };

const KINDS: { id: Kind; label: string; hint: string; ideas: string[] }[] = [
  { id: "areas", label: "Edit areas", hint: "Draw any shape on any moment; only those areas change", ideas: [] },
  { id: "look", label: "Colours", hint: "Colours, style, mood", ideas: ["warm golden colours", "cool blue tones", "black and white film", "vivid, saturated colours", "soft pastel look", "anime style"] },
  { id: "light", label: "Light & weather", hint: "Time of day, light, weather", ideas: ["at sunset", "at night with city lights", "foggy morning", "heavy rain", "snowing", "dramatic side light"] },
  { id: "camera", label: "Camera", hint: "Angle and movement (a new take of the same scene)", ideas: ["close-up shot", "wide shot", "seen from above, drone shot", "low angle shot", "slow pan to the left", "slow push in"] },
  { id: "remove", label: "Remove", hint: "Mark the area on the video, then say what to take out", ideas: ["the person", "the car", "the text", "the bird", "the boat"] },
  { id: "add", label: "Add", hint: "Mark where it goes on the video, then say what to add", ideas: ["a small boat", "a flock of birds", "a red kite", "a lantern", "a dog"] },
  { id: "longer", label: "Longer", hint: "Continue the video: what happens next", ideas: [] },
  { id: "trim", label: "Trim & speed", hint: "Cut the start or end, slow down or speed up (instant)", ideas: [] },
  { id: "free", label: "Anything", hint: "Describe any change", ideas: [] },
];

/** Tools in groups, so the list reads as a few choices instead of nine. */
const GROUPS: { label: string; ids: Kind[] }[] = [
  { label: "Appearance", ids: ["look", "light", "camera"] },
  { label: "Objects", ids: ["areas", "remove", "add"] },
  { label: "Timing", ids: ["longer", "trim"] },
  { label: "Free", ids: ["free"] },
];

const AMOUNTS = [
  { value: "small", label: "A little", strength: 0.35 },
  { value: "medium", label: "Some", strength: 0.55 },
  { value: "big", label: "A lot", strength: 0.75 },
] as const;
type Amount = (typeof AMOUNTS)[number]["value"];

export const needsBox = (k: Kind) => k === "remove" || k === "add";
export const needsPaint = (k: Kind) => k === "areas";

const MODES: { value: RegionMode; label: string; placeholder: string }[] = [
  { value: "change", label: "Change", placeholder: "What it becomes, e.g. a tiger" },
  { value: "remove", label: "Remove", placeholder: "What to take out (optional), e.g. the car" },
  { value: "restyle", label: "Restyle", placeholder: "How it should look, e.g. made of gold" },
  { value: "text", label: "Text", placeholder: "The new words, e.g. SALE 50%" },
];

/** Region edit: only the marked areas are regenerated, everything else stays exactly as it was. */
export function regionRequest(job: Job, regions: Region[]): JobRequest {
  const r = job.request;
  return {
    ...sizeOf(r), prompt: r.prompt, seed: r.seed, preview: true, source_id: job.id, preset: "vace",
    region_video: job.remote_output ?? job.output ?? undefined, regions: regionsJson(regions),
  };
}

export const regionReady = (rg: Region) => rg.mode === "remove" || rg.instruction.trim().length > 0;

function sizeOf(r: JobRequest): Partial<JobRequest> {
  return { size: r.size, width: r.width, height: r.height, upscale: r.upscale };
}

export const clipFps = (job: Job): number => (metricsOf(job) as { fps?: number }).fps || 16;

export function clipSeconds(job: Job): number {
  const m = metricsOf(job) as { frames?: number; fps?: number };
  if (m.frames) return m.frames / (m.fps || 16);
  return job.request.seconds ?? 2;
}

/** Build the request for an edit of `job`. */
export function editRequest(job: Job, kind: Kind, text: string, opts: { amount: Amount; box: Box; more: number; trim: [number, number]; speed: number }): JobRequest {
  const r = job.request;
  const src = job.remote_output ?? job.output ?? undefined;
  const base: JobRequest = {
    ...sizeOf(r),
    prompt: r.prompt,
    preset: r.preset,
    seconds: r.seconds,
    seed: r.seed,
    negative_prompt: r.negative_prompt,
    preview: true,
    source_id: job.id,
  };
  const strength = AMOUNTS.find((a) => a.value === opts.amount)!.strength;
  const box = `${opts.box.x.toFixed(3)},${opts.box.y.toFixed(3)},${opts.box.w.toFixed(3)},${opts.box.h.toFixed(3)}`;
  switch (kind) {
    case "camera":
      return { ...base, prompt: `${r.prompt}, ${text}` }; // a new take: same scene and seed, new framing
    case "remove":
      return { ...base, preset: "vace", vace_video: src, vace_box: box, prompt: `${r.prompt}, empty background where ${text} was`, negative_prompt: text };
    case "add":
      return { ...base, preset: "vace", vace_video: src, vace_box: box, prompt: `${r.prompt}, ${text}` };
    case "longer":
      return { ...base, preset: "vace", continue_video: src, seconds: opts.more, prompt: text ? `${r.prompt}, then ${text}` : r.prompt };
    case "trim":
      return { prompt: r.prompt, source_id: job.id, trim_video: src, trim: `${opts.trim[0].toFixed(2)},${opts.trim[1].toFixed(2)}`, speed: opts.speed };
    default:
      return { ...base, init_video: src, init_strength: strength, prompt: `${r.prompt}, ${text}` };
  }
}

interface Props {
  job: Job;
  kind: Kind | null;
  setKind: (k: Kind | null) => void;
  box: Box;
  onEdit: (req: JobRequest, change: string) => void;
  regions: Region[];
  setRegions: (r: Region[]) => void;
  tool: Tool;
  setTool: (t: Tool) => void;
  active: number | null;
  setActive: (id: number | null) => void;
}

export function EditPanel({ job, kind, setKind, box, onEdit, regions, setRegions, tool, setTool, active, setActive }: Props) {
  const [text, setText] = useState("");
  const [amount, setAmount] = useState<Amount>("medium");
  const [more, setMore] = useState(2);
  const len = Math.max(0.5, clipSeconds(job));
  const [trim, setTrim] = useState<[number, number]>([0, len]);
  const [speed, setSpeed] = useState(1);
  const beta = useBeta();
  const k = KINDS.find((x) => x.id === kind);
  const fps = (metricsOf(job) as { fps?: number }).fps || 16;
  const patch = (id: number, p: Partial<Region>) => setRegions(regions.map((r) => (r.id === id ? { ...r, ...p } : r)));
  const applyRegions = () => {
    const ready = regions.filter(regionReady);
    if (!ready.length) return;
    const label = ready.map((r) => (r.mode === "remove" ? `remove ${r.remove_what || "area"}` : `${r.mode} to ${r.instruction}`)).join("; ");
    onEdit(regionRequest(job, ready), label.length > 80 ? `${ready.length} areas edited` : label);
    setRegions([]);
  };

  const apply = (value = text) => {
    const t = value.trim();
    if (!kind) return;
    if (kind !== "longer" && kind !== "trim" && !t) return;
    const label =
      kind === "remove" ? `remove ${t}` : kind === "add" ? `add ${t}` : kind === "longer" ? `+${more} s${t ? `: ${t}` : ""}`
      : kind === "trim" ? `trim ${trim[0].toFixed(1)}-${trim[1].toFixed(1)} s${speed !== 1 ? `, ${speed}x` : ""}` : t;
    onEdit(editRequest(job, kind, t, { amount, box, more, trim, speed }), label);
    setText("");
  };

  return (
    <div className="edit">
      <div className="edit__h"><Icon name="edit" size={14} />Edit this video<span>Every edit makes a new version</span></div>
      {GROUPS.map((g) => {
        const tools = KINDS.filter((x) => g.ids.includes(x.id) && (beta || x.id !== "areas"));
        return (
          <div key={g.label} className="edit__group">
            <span className="edit__glabel" id={`eg-${g.label}`}>{g.label}</span>
            <div className="edit__kinds" role="radiogroup" aria-labelledby={`eg-${g.label}`}>
              {tools.map((x) => (
                <button key={x.id} role="radio" aria-checked={kind === x.id} className="chip" title={x.hint}
                  onClick={() => setKind(kind === x.id ? null : x.id)}>
                  <Icon name={KIND_ICON[x.id]} size={13} />
                  {x.label}
                </button>
              ))}
            </div>
          </div>
        );
      })}
      {!kind || !k ? (
        <p className="hint">Pick what to change. Nothing is drawn on the video until you pick a tool, and every edit makes a new version.</p>
      ) : (<>
      {needsBox(kind) && <p className="note note--muted">Drag on the video to mark the area. Only that area changes.</p>}
      {k.ideas.length > 0 && (
        <div className="edit__ideas" key={kind}>
          {k.ideas.map((i, n) => (
            <button key={i} className="idea-chip" style={{ ["--i" as string]: n }} onClick={() => setText(i)} title="Use this as the change, then press Make new version">
              {i}
            </button>
          ))}
        </div>
      )}

      {kind === "areas" ? (
        <div className="areas">
          <div className="areas__tools" role="radiogroup" aria-label="Drawing tool">
            {TOOLS.map((t) => (
              <button key={t.id} role="radio" aria-checked={tool === t.id} className="chip" onClick={() => setTool(t.id)}>
                <Icon name={t.icon} size={13} />{t.label}
              </button>
            ))}
            <span className="note note--muted">Scrub to any moment, then draw. Add as many areas as you like.</span>
          </div>
          {regions.map((rg, n) => {
            const m = MODES.find((x) => x.value === rg.mode)!;
            return (
              <div key={rg.id} className={`area${rg.id === active ? " is-active" : ""}`} onClick={() => setActive(rg.id)}>
                <span className="area__dot" style={{ background: rg.colour }} aria-hidden="true" />
                <b className="area__n">Area {n + 1}</b>
                <Seg label={`What to do with area ${n + 1}`} value={rg.mode} onChange={(v) => patch(rg.id, { mode: v })}
                  options={MODES.map((x) => ({ value: x.value, label: x.label }))} />
                <input className="input" value={rg.mode === "remove" ? rg.remove_what ?? "" : rg.instruction} placeholder={m.placeholder}
                  onChange={(e) => patch(rg.id, rg.mode === "remove" ? { remove_what: e.target.value } : { instruction: e.target.value })} />
                <label className="area__span">
                  From <input type="number" min={0} max={len} step={0.1} value={(rg.start / fps).toFixed(1)}
                    onChange={(e) => patch(rg.id, { start: Math.min(rg.frame, Math.max(0, Math.round(Number(e.target.value) * fps))) })} /> s
                  to <input type="number" min={0} max={len} step={0.1} value={(rg.end / fps).toFixed(1)}
                    onChange={(e) => patch(rg.id, { end: Math.max(rg.frame, Math.round(Number(e.target.value) * fps)) })} /> s
                </label>
                <label className="area__fix" title="Keep the area where you drew it (a sign, a logo) instead of following movement">
                  <input type="checkbox" checked={rg.track === "fixed"} onChange={(e) => patch(rg.id, { track: e.target.checked ? "fixed" : "flow" })} /> Stays still
                </label>
                <button className="btn btn--ghost btn--xs" aria-label={`Delete area ${n + 1}`} onClick={(e) => { e.stopPropagation(); setRegions(regions.filter((x) => x.id !== rg.id)); }}>
                  <Icon name="x" size={12} />
                </button>
              </div>
            );
          })}
          <div className="edit__row">
            <button className="btn btn--accent" disabled={!regions.some(regionReady)} onClick={applyRegions}>
              <Icon name="check" size={14} />Change {regions.length > 1 ? `these ${regions.length} areas` : "this area"}
            </button>
          </div>
          <p className="note note--muted">Only the marked areas are made again; every other pixel stays exactly as it was. Text is drawn with a real font so the spelling is right.</p>
        </div>
      ) : kind === "trim" ? (
        <div className="edit__trim">
          <label className="trimrow">
            <span>Start</span>
            <input className="range" type="range" min={0} max={len} step={0.05} value={trim[0]}
              style={{ ["--fill" as string]: `${(trim[0] / len) * 100}%` }}
              onChange={(e) => setTrim([Math.min(Number(e.target.value), trim[1] - 0.25), trim[1]])} />
            <b>{trim[0].toFixed(2)} s</b>
          </label>
          <label className="trimrow">
            <span>End</span>
            <input className="range" type="range" min={0} max={len} step={0.05} value={trim[1]}
              style={{ ["--fill" as string]: `${(trim[1] / len) * 100}%` }}
              onChange={(e) => setTrim([trim[0], Math.max(Number(e.target.value), trim[0] + 0.25)])} />
            <b>{trim[1].toFixed(2)} s</b>
          </label>
          <div className="edit__row">
            <Seg label="Speed" value={speed} onChange={setSpeed}
              options={[{ value: 0.5, label: "0.5x slow" }, { value: 0.75, label: "0.75x" }, { value: 1, label: "1x" }, { value: 1.5, label: "1.5x" }, { value: 2, label: "2x fast" }]} />
            <button className="btn btn--accent" onClick={() => apply()}><Icon name="check" size={14} />Make new version</button>
          </div>
        </div>
      ) : (
        <div className="edit__row">
          <input
            className="input"
            value={text}
            placeholder={
              kind === "remove" ? "What to take out, e.g. the person" : kind === "add" ? "What to add, e.g. a red kite"
              : kind === "longer" ? "What happens next (optional), e.g. the boat turns left" : k.hint + "…"
            }
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && apply()}
          />
          {kind === "longer" ? (
            <Seg label="How much longer" value={more} onChange={setMore}
              options={[{ value: 2, label: "+2 s" }, { value: 3, label: "+3 s" }, { value: 5, label: "+5 s" }]} />
          ) : (
            kind !== "camera" && !needsBox(kind) && (
              <Seg label="How much to change" value={amount} options={AMOUNTS.map((a) => ({ value: a.value, label: a.label }))} onChange={setAmount} />
            )
          )}
          <button className="btn btn--accent" disabled={kind !== "longer" && !text.trim()} onClick={() => apply()}>
            <Icon name="check" size={14} />
            Make new version
          </button>
        </div>
      )}
      {kind === "camera" && <p className="note note--muted">Camera changes make a new take of the same scene: details can differ.</p>}
      {(kind === "longer" || needsBox(kind)) && (
        <p className="note note--muted">Uses the video editing model (a one-time 3–4 GB download on each new Kaggle session).</p>
      )}
      </>)}
    </div>
  );
}
