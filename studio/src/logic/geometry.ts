// Clip shape and size rules, shared by the Create inspector, the request and the clip facts.
// The request carries the final size once. The engine alone renders smaller and upscales (1080p).

export type Shape = "wide" | "tall" | "square";
export const SIZES = ["360p", "480p", "540p", "720p", "1080p"] as const;
export type Size = (typeof SIZES)[number];
export const SHAPES: { value: Shape; label: string; ratio: string; title: string }[] = [
  { value: "wide", label: "Wide", ratio: "Model ratio", title: "The model's own wide frame, close to 16:9" },
  { value: "tall", label: "Tall", ratio: "9:16", title: "9:16, for phones, Reels and Shorts" },
  { value: "square", label: "Square", ratio: "1:1", title: "1:1, for feeds" },
];

export const snap16 = (n: number) => Math.max(16, Math.round(n / 16) * 16);
const SHORT: Record<Size, number> = { "360p": 360, "480p": 480, "540p": 544, "720p": 720, "1080p": 1088 };

export interface SizeRequest {
  size?: string;
  width?: number;
  height?: number;
  upscale?: number;
}

/** What to send for a shape and size. Wide uses the engine's named sizes (the model keeps its own ratio).
 *  Tall and square send the final width and height. 1080p is rendered at half size and upscaled ×2 by the
 *  engine, so both halves are multiples of 16 and the final frame is twice that. */
export function shapeRequest(shape: Shape, size: string): SizeRequest {
  if (shape === "wide") return { size };
  const short = SHORT[size as Size] ?? parseInt(size, 10);
  if (!short) return { size };
  const big = short >= 1080;
  const unit = big ? snap16(short / 2) : snap16(short);
  const long = snap16((unit * 16) / 9);
  const scale = big ? 2 : 1;
  const dims = shape === "tall" ? { width: unit * scale, height: long * scale } : { width: unit * scale, height: unit * scale };
  return big ? { ...dims, upscale: 2 } : dims;
}

/** The frame the engine will deliver, when it is known before rendering (tall and square). Wide depends on
 *  the model's own ratio, so it is read from the finished clip instead. */
export function plannedDims(shape: Shape, size: string): { width: number; height: number } | null {
  const r = shapeRequest(shape, size);
  return r.width && r.height ? { width: r.width, height: r.height } : null;
}

/** "1088 × 1920", or the named size when the exact frame comes from the model. */
export function sizeLabel(shape: Shape, size: string): string {
  const d = plannedDims(shape, size);
  return d ? `${d.width} × ${d.height}` : size;
}
