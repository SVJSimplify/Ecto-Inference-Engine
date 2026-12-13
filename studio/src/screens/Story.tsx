import { useMemo, useState } from "react";
import { clipPath, isGif, type Job, type JobRequest } from "../engine";
import { clipSeconds } from "../components/EditPanel";
import { Media } from "../components/Media";
import { Icon } from "../components/Icon";
import { Seg } from "../components/Seg";

interface Item {
  id: string;
  start: string;
  end: string;
}

/** Story: put finished clips in order, cut each, and join them into one video (no AI step, takes seconds). */
export function Story({ jobs, onSubmit }: { jobs: Job[]; onSubmit: (r: JobRequest) => Promise<unknown> }) {
  const clips = useMemo(() => jobs.filter((j) => j.status === "done" && j.output && !isGif(j)), [jobs]);
  const byId = useMemo(() => new Map(clips.map((j) => [j.id, j])), [clips]);
  const [items, setItems] = useState<Item[]>([]);
  const [transition, setTransition] = useState<"cut" | "fade">("fade");
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);

  const live = items.filter((it) => byId.has(it.id));
  const span = (it: Item) => {
    const len = clipSeconds(byId.get(it.id)!);
    const s = Math.max(0, parseFloat(it.start) || 0);
    const e = Math.min(len, parseFloat(it.end) || len);
    return { s, e, len };
  };
  const total = live.reduce((t, it) => t + Math.max(0, span(it).e - span(it).s), 0) - (transition === "fade" ? 0.5 * Math.max(0, live.length - 1) : 0);

  const move = (i: number, d: number) =>
    setItems((xs) => {
      const n = [...xs];
      const j = i + d;
      if (j < 0 || j >= n.length) return xs;
      [n[i], n[j]] = [n[j], n[i]];
      return n;
    });
  const set = (i: number, k: "start" | "end", v: string) => setItems((xs) => xs.map((x, n) => (n === i ? { ...x, [k]: v } : x)));

  async function join() {
    setErr("");
    if (live.length < 2) return setErr("Add at least two clips.");
    const cuts = live.map((it) => {
      const { s, e, len } = span(it);
      return s > 0 || e < len - 0.01 ? [s, e] : null;
    });
    setBusy(true);
    try {
      await onSubmit({
        prompt: `Story: ${byId.get(live[0].id)!.request.prompt}`.slice(0, 300),
        stitch_videos: live.map((it) => clipPath(byId.get(it.id)!)),
        stitch_ids: live.map((it) => it.id),
        stitch_cuts: JSON.stringify(cuts),
        transition,
        transition_s: 0.5,
      });
      setItems([]);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="library story">
      <div className="library__head">
        <div>
          <h1>Story</h1>
          <p className="hint">Pick clips in order, cut each if you like, and join them into one video.</p>
        </div>
      </div>

      {live.length > 0 && (
        <ol className="strip">
          {live.map((it, i) => {
            const j = byId.get(it.id)!;
            const { len } = span(it);
            return (
              <li key={`${it.id}-${i}`} className="strip__it">
                <span className="strip__n mono">{i + 1}</span>
                <Media job={j} muted playsInline preload="metadata" className="strip__v" />
                <span className="strip__p">{j.request.prompt}</span>
                <label className="strip__t">From<input className="input input--seed mono" inputMode="decimal" placeholder="0" value={it.start} onChange={(e) => set(i, "start", e.target.value)} /></label>
                <label className="strip__t">to<input className="input input--seed mono" inputMode="decimal" placeholder={len.toFixed(1)} value={it.end} onChange={(e) => set(i, "end", e.target.value)} />s</label>
                <button className="iconbtn" aria-label="Move up" onClick={() => move(i, -1)} disabled={i === 0}><Icon name="up" size={14} /></button>
                <button className="iconbtn" aria-label="Move down" onClick={() => move(i, 1)} disabled={i === live.length - 1}><Icon name="down" size={14} /></button>
                <button className="iconbtn" aria-label="Remove" onClick={() => setItems((xs) => xs.filter((_, n) => n !== i))}><Icon name="x" size={14} /></button>
              </li>
            );
          })}
        </ol>
      )}

      <div className="row story__bar">
        <Seg label="Between clips" value={transition} onChange={setTransition}
          options={[{ value: "fade" as const, label: "Fade between" }, { value: "cut" as const, label: "Straight cut" }]} />
        <span className="hint">{live.length} {live.length === 1 ? "clip" : "clips"} · about {Math.max(0, total).toFixed(1)} s</span>
        <button className="btn btn--accent" disabled={busy || live.length < 2} onClick={() => void join()}>
          <Icon name="film" size={14} />{busy ? "Joining" : "Join into one video"}
        </button>
      </div>
      {err && <p className="hint hint--err">{err}</p>}

      {clips.length === 0 ? (
        <p className="hint">Make a few clips on the Create tab first.</p>
      ) : (
        <div className="grid">
          {clips.map((j, i) => (
            <button key={j.id} className="card" style={{ ["--i" as string]: Math.min(i, 12) }} title="Add to the story"
              onClick={() => setItems((xs) => [...xs, { id: j.id, start: "", end: "" }])}>
              <Media job={j} muted loop playsInline preload="metadata"
                onMouseEnter={(e) => e.currentTarget.play().catch(() => {})} onMouseLeave={(e) => e.currentTarget.pause()} />
              <span className="card__badges"><span className="thumb__tag">Add</span></span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
