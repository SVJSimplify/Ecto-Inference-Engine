// Mark any area of the video, at any moment, in any shape: lasso, box, ellipse or brush. Each mark is a
// region with its own instruction; Ecto follows it through the clip and regenerates only inside it.
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Icon, type IconName } from "./Icon";

export type Tool = "lasso" | "rect" | "ellipse" | "brush";
export type RegionMode = "change" | "remove" | "restyle" | "text";
export type Pt = [number, number];
export type Shape =
  | { type: "polygon"; points: Pt[] }
  | { type: "rect" | "ellipse"; x: number; y: number; w: number; h: number }
  | { type: "brush"; size: number; strokes: Pt[][] };

export interface Region {
  id: number;
  colour: string;
  frame: number;
  start: number;
  end: number;
  shape: Shape;
  mode: RegionMode;
  instruction: string;
  /** For Remove: what is being taken out (helps the model not redraw it). */
  remove_what?: string;
  track: "flow" | "fixed";
}

export const REGION_COLOURS = ["#ff5c7a", "#4fc3ff", "#ffd54f", "#7cf29a", "#c792ff", "#ff9f43"];
export const TOOLS: { id: Tool; label: string; icon: IconName }[] = [
  { id: "lasso", label: "Lasso", icon: "lasso" },
  { id: "rect", label: "Box", icon: "square" },
  { id: "ellipse", label: "Ellipse", icon: "circle" },
  { id: "brush", label: "Brush", icon: "brush" },
];

const BRUSH = 0.04;

function shapePath(s: Shape): string {
  if (s.type === "polygon") return s.points.length ? `M${s.points.map((p) => p.join(" ")).join("L")}Z` : "";
  if (s.type === "rect") return `M${s.x} ${s.y}h${s.w}v${s.h}h${-s.w}Z`;
  if (s.type === "ellipse") {
    const rx = s.w / 2, ry = s.h / 2, cx = s.x + rx, cy = s.y + ry;
    return `M${cx - rx} ${cy}a${rx} ${ry} 0 1 0 ${2 * rx} 0a${rx} ${ry} 0 1 0 ${-2 * rx} 0Z`;
  }
  if (s.type !== "brush") return "";
  return s.strokes.map((st) => (st.length ? `M${st.map((p) => p.join(" ")).join("L")}` : "")).join("");
}

interface Props {
  fps: number;
  frames: number;
  regions: Region[];
  setRegions: (r: Region[]) => void;
  tool: Tool;
  active: number | null;
  setActive: (id: number | null) => void;
}

export function RegionPainter({ fps, frames, regions, setRegions, tool, active, setActive }: Props) {
  const layer = useRef<HTMLDivElement>(null);
  const video = useRef<HTMLVideoElement | null>(null);
  const [rect, setRect] = useState<{ l: number; t: number; w: number; h: number } | null>(null);
  const [frame, setFrame] = useState(0);
  const [draft, setDraft] = useState<Shape | null>(null);
  const start = useRef<Pt | null>(null);

  // Cover exactly the picture inside the letterbox, and pause the clip so marks land on one frame.
  useLayoutEffect(() => {
    const el = layer.current?.parentElement;
    const v = el?.querySelector("video") ?? null;
    video.current = v;
    if (!el || !v) return;
    v.pause();
    const place = () => {
      const W = el.clientWidth, H = el.clientHeight;
      const a = v.videoWidth && v.videoHeight ? v.videoWidth / v.videoHeight : 16 / 9;
      const w = Math.min(W, H * a), h = w / a;
      setRect({ l: (W - w) / 2, t: (H - h) / 2, w, h });
    };
    const tick = () => setFrame(Math.min(frames - 1, Math.round(v.currentTime * fps)));
    place();
    v.addEventListener("loadedmetadata", place);
    v.addEventListener("timeupdate", tick);
    v.addEventListener("seeked", tick);
    const ro = new ResizeObserver(place);
    ro.observe(el);
    return () => {
      v.removeEventListener("loadedmetadata", place);
      v.removeEventListener("timeupdate", tick);
      v.removeEventListener("seeked", tick);
      ro.disconnect();
    };
  }, [fps, frames]);

  useEffect(() => () => void video.current?.play().catch(() => {}), []);

  const seek = (f: number) => {
    if (video.current) video.current.currentTime = (f + 0.5) / fps;
    setFrame(f);
  };

  const at = (e: React.PointerEvent): Pt => {
    const r = layer.current!.getBoundingClientRect();
    return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
  };

  const down = (e: React.PointerEvent) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    const p = at(e);
    start.current = p;
    if (tool === "lasso") setDraft({ type: "polygon", points: [p] });
    else if (tool === "brush") {
      const cur = regions.find((r) => r.id === active && r.shape.type === "brush" && r.frame === frame);
      setDraft({ type: "brush", size: BRUSH, strokes: [...(cur?.shape.type === "brush" ? cur.shape.strokes : []), [p]] });
    } else setDraft({ type: tool, x: p[0], y: p[1], w: 0, h: 0 });
  };

  const move = (e: React.PointerEvent) => {
    if (!draft || !start.current) return;
    const p = at(e), s = start.current;
    if (draft.type === "polygon") setDraft({ ...draft, points: [...draft.points, p] });
    else if (draft.type === "brush") {
      const strokes = draft.strokes.slice();
      strokes[strokes.length - 1] = [...strokes[strokes.length - 1], p];
      setDraft({ ...draft, strokes });
    } else setDraft({ ...draft, x: Math.min(p[0], s[0]), y: Math.min(p[1], s[1]), w: Math.abs(p[0] - s[0]), h: Math.abs(p[1] - s[1]) });
  };

  const up = () => {
    const d = draft;
    setDraft(null);
    start.current = null;
    if (!d) return;
    const tiny = (d.type === "polygon" && d.points.length < 4) || ((d.type === "rect" || d.type === "ellipse") && (d.w < 0.015 || d.h < 0.015));
    if (tiny) return;
    const cur = regions.find((r) => r.id === active);
    if (d.type === "brush" && cur && cur.shape.type === "brush" && cur.frame === frame) {
      setRegions(regions.map((r) => (r.id === cur.id ? { ...r, shape: d } : r)));
      return;
    }
    const id = Math.max(0, ...regions.map((r) => r.id)) + 1;
    const colour = REGION_COLOURS[(id - 1) % REGION_COLOURS.length];
    setRegions([...regions, { id, colour, frame, start: 0, end: frames - 1, shape: d, mode: "change", instruction: "", track: "flow" }]);
    setActive(id);
  };

  const shown = regions.filter((r) => frame >= r.start && frame <= r.end);
  return (
    <>
      <div
        ref={layer}
        className="paint"
        style={rect ? { left: rect.l, top: rect.t, width: rect.w, height: rect.h } : { inset: 0 }}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={up}
        onPointerCancel={up}
      >
        <svg viewBox="0 0 1 1" preserveAspectRatio="none" className="paint__svg">
          {shown.map((r) => (
            <path key={r.id} d={shapePath(r.shape)} className={`paint__shape${r.id === active ? " is-active" : ""}`}
              style={{ ["--c" as string]: r.colour, strokeWidth: r.shape.type === "brush" ? r.shape.size : undefined }}
              fillRule="nonzero" data-brush={r.shape.type === "brush" || undefined}
              onPointerDown={(e) => { if (tool !== "brush") { e.stopPropagation(); setActive(r.id); } }} />
          ))}
          {draft && <path d={shapePath(draft)} className="paint__shape is-draft" data-brush={draft.type === "brush" || undefined}
            style={{ strokeWidth: draft.type === "brush" ? draft.size : undefined }} />}
        </svg>
        {!regions.length && <span className="paint__hint">Pause on any moment and draw around what to change</span>}
      </div>
      <div className="paint__scrub">
        <button className="btn btn--ghost btn--xs" onClick={() => seek(Math.max(0, frame - 1))} aria-label="Previous frame"><Icon name="chevron" size={12} className="flip" /></button>
        <input className="range" type="range" min={0} max={Math.max(0, frames - 1)} value={frame} aria-label="Frame"
          style={{ ["--fill" as string]: `${(frame / Math.max(1, frames - 1)) * 100}%` }} onChange={(e) => seek(Number(e.target.value))} />
        <button className="btn btn--ghost btn--xs" onClick={() => seek(Math.min(frames - 1, frame + 1))} aria-label="Next frame"><Icon name="chevron" size={12} /></button>
        <span className="mono paint__t">{(frame / fps).toFixed(2)} s</span>
      </div>
    </>
  );
}

/** What the engine gets: coordinates as fractions of the frame, frames as indices. */
export function regionsJson(regions: Region[]): string {
  return JSON.stringify(regions.map(({ id, frame, start, end, shape, mode, instruction, remove_what, track }) =>
    ({ id, frame, start, end, shape, mode, instruction, remove_what, track })));
}
