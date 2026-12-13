"""Region editing: regenerate only the parts of a video the user marked, in any shape, at any time.

Plan: docs/region_edit_plan.md. A region is drawn on one frame (lasso, rectangle, ellipse or brush), followed
across its time span (optical flow, SAM 2 or fixed), then inpainted with Wan VACE inside a crop around it.
Everything outside the soft mask is pasted back from the original, so those pixels never change.
Pure numpy + PIL (+ OpenCV for flow), so all of it is tested on CPU.
"""
from __future__ import annotations

import json
from pathlib import Path

MODES = ("change", "remove", "restyle", "text")
REMOVE_PROMPT = "empty background continuing the surroundings, nothing there"


# ---------------------------------------------------------------- regions
def parse_regions(spec, n_frames: int) -> list[dict]:
    """spec: JSON text, @file or a list. Coordinates are fractions of the frame; frames are indices."""
    if isinstance(spec, str):
        spec = spec.strip()
        if spec.startswith("@"):
            spec = Path(spec[1:]).expanduser().read_text(encoding="utf-8")
        spec = json.loads(spec) if spec else []
    if isinstance(spec, dict):
        spec = spec.get("regions", [])
    out = []
    for i, r in enumerate(spec):
        mode = str(r.get("mode", "change")).lower()
        if mode not in MODES:
            raise ValueError(f"region {i + 1}: mode must be one of {', '.join(MODES)}")
        shape = r.get("shape") or {}
        if shape.get("type") not in ("polygon", "rect", "ellipse", "brush"):
            raise ValueError(f"region {i + 1}: shape type must be polygon, rect, ellipse or brush")
        last = max(0, n_frames - 1)
        frame = min(max(0, int(r.get("frame", 0))), last)
        start = min(max(0, int(r.get("start", 0))), frame)
        end = max(min(last, int(r.get("end", last))), frame)
        text = str(r.get("instruction", "")).strip()
        if mode in ("change", "restyle", "text") and not text:
            raise ValueError(f"region {i + 1}: say what it should become")
        out.append({"id": r.get("id", i + 1), "frame": frame, "start": start, "end": end, "shape": shape, "mode": mode,
                    "instruction": text, "remove_what": str(r.get("remove_what", "")).strip(),
                    "track": str(r.get("track", "flow")).lower(), "model_text": bool(r.get("model_text", False))})
    return out


def rasterize(shape: dict, width: int, height: int, np_mod, pil_image_mod):
    """Shape (fractions of the frame) -> uint8 mask 0/255."""
    from PIL import ImageDraw

    img = pil_image_mod.new("L", (width, height), 0)
    d = ImageDraw.Draw(img)
    kind = shape["type"]
    sx = lambda v: float(v) * width  # noqa: E731
    sy = lambda v: float(v) * height  # noqa: E731
    if kind == "polygon":
        pts = [(sx(x), sy(y)) for x, y in shape["points"]]
        if len(pts) >= 3:
            d.polygon(pts, fill=255)
    elif kind in ("rect", "ellipse"):
        box = [sx(shape["x"]), sy(shape["y"]), sx(shape["x"] + shape["w"]), sy(shape["y"] + shape["h"])]
        (d.rectangle if kind == "rect" else d.ellipse)(box, fill=255)
    else:  # brush: strokes of points with a width (fraction of the frame width)
        r = max(1.0, float(shape.get("size", 0.03)) * width / 2)
        for stroke in shape.get("strokes", []):
            pts = [(sx(x), sy(y)) for x, y in stroke]
            if len(pts) > 1:
                d.line(pts, fill=255, width=int(2 * r), joint="curve")
            for x, y in pts:
                d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    return np_mod.asarray(img, dtype=np_mod.uint8)


# ---------------------------------------------------------------- tracking
def _flow_warp(mask, src_rgb, dst_rgb, cv2, np_mod):
    """Move mask (drawn on src) to dst: backward flow dst->src, then sample."""
    g_src = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2GRAY)
    g_dst = cv2.cvtColor(dst_rgb, cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(g_dst, g_src, None)
    h, w = mask.shape
    gx, gy = np_mod.meshgrid(np_mod.arange(w, dtype=np_mod.float32), np_mod.arange(h, dtype=np_mod.float32))
    warped = cv2.remap(mask, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    warped = (warped > 127).astype(np_mod.uint8) * 255
    k = np_mod.ones((3, 3), np_mod.uint8)
    return cv2.morphologyEx(warped, cv2.MORPH_CLOSE, k)  # fill pin-holes the warp leaves


def track_masks(frames, mask0, region: dict, np_mod, sam2_tracker=None) -> dict:
    """Mask for every frame in region start..end, following what was drawn on region['frame']."""
    a, s, e = region["frame"], region["start"], region["end"]
    out = {a: mask0}
    method = region.get("track", "flow")
    if method == "sam2" and sam2_tracker is not None:
        try:
            return sam2_tracker(frames, mask0, a, s, e)
        except Exception:
            method = "flow"
    if method == "fixed":
        return {i: mask0 for i in range(s, e + 1)}
    try:
        import cv2
    except ImportError:
        return {i: mask0 for i in range(s, e + 1)}  # no OpenCV: the mask stays where it was drawn
    for i in range(a + 1, e + 1):
        out[i] = _flow_warp(out[i - 1], frames[i - 1], frames[i], cv2, np_mod)
    for i in range(a - 1, s - 1, -1):
        out[i] = _flow_warp(out[i + 1], frames[i + 1], frames[i], cv2, np_mod)
    return out


def soft_alpha(mask, np_mod, pil_image_mod, dilate_frac: float = 0.012, feather_frac: float = 0.02):
    """Grow the mask a little (the model needs room at the edge), then feather it. Returns float 0..1, HxWx1."""
    from PIL import ImageFilter

    h, w = mask.shape
    img = pil_image_mod.fromarray(mask, "L")
    grow = max(1, int(round(dilate_frac * max(w, h))))
    img = img.filter(ImageFilter.MaxFilter(grow * 2 + 1))
    img = img.filter(ImageFilter.GaussianBlur(max(1.0, feather_frac * max(w, h) / 2)))
    return np_mod.asarray(img, dtype=np_mod.float32)[..., None] / 255.0


# ---------------------------------------------------------------- crop, windows, passes
def crop_box(masks: list, width: int, height: int, out_w: int, out_h: int, pad: float = 0.15, max_up: float = 2.0):
    """Box (x0, y0, x1, y1) around the union of masks, padded, with the model's aspect ratio, never scaled up
    more than max_up. Returns None when the masks are empty."""
    import numpy as np

    union = np.zeros((height, width), bool)
    for m in masks:
        union |= m > 0
    ys, xs = np.nonzero(union)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    bw, bh = (x1 - x0) * (1 + 2 * pad), (y1 - y0) * (1 + 2 * pad)
    aspect = out_w / out_h
    bw, bh = max(bw, bh * aspect), max(bh, bw / aspect)
    bw, bh = max(bw, out_w / max_up), max(bh, out_h / max_up)
    if bw > width:
        bw, bh = width, width / aspect
    if bh > height:
        bh, bw = height, height * aspect
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bx0 = int(round(min(max(0, cx - bw / 2), width - bw)))
    by0 = int(round(min(max(0, cy - bh / 2), height - bh)))
    return bx0, by0, bx0 + int(round(bw)), by0 + int(round(bh))


def windows(start: int, end: int, size: int, overlap: int) -> list[tuple[int, int, int]]:
    """(first, last, kept) frame windows covering start..end; kept = frames re-used from the previous window."""
    out, s, kept = [], start, 0
    while True:
        e = min(end, s + size - 1)
        out.append((s, e, kept))
        if e >= end:
            return out
        kept = min(overlap, size // 4, e - s)
        s = e + 1 - kept


def group_passes(regions: list[dict]) -> list[dict]:
    """Regions with the same mode and instruction share one model pass; different ones run in order.
    Text regions first erase the old text (a remove pass), then draw the new text in the font pass."""
    groups: dict = {}
    for r in regions:
        mode = "remove" if r["mode"] == "text" and not r["model_text"] else r["mode"]
        instr = r["instruction"] if mode != "remove" else r.get("remove_what", "")
        key = (mode, instr.lower())
        g = groups.setdefault(key, {"mode": mode, "instruction": instr, "regions": []})
        g["regions"].append(r)
    return list(groups.values())


def pass_prompt(group: dict) -> tuple[str, str]:
    """(prompt, extra negative) for a pass."""
    if group["mode"] == "remove":
        what = ", ".join(sorted({r.get("remove_what") or "" for r in group["regions"]} - {""}))
        return REMOVE_PROMPT, what
    if group["mode"] == "restyle":
        return f"the same subject, {group['instruction']}", ""
    return group["instruction"], ""


# ---------------------------------------------------------------- paste and text
def paste(orig, gen, alpha, np_mod):
    out = orig.astype(np_mod.float32) * (1 - alpha) + gen.astype(np_mod.float32) * alpha
    return out.round().clip(0, 255).astype(np_mod.uint8)


def _font(size: int):
    from PIL import ImageFont

    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def text_colour(orig_frame, mask, np_mod):
    """Colour of the old text: the pixels in the region that differ most from the region's median."""
    px = orig_frame[mask > 0].astype(np_mod.float32)
    if len(px) == 0:
        return (255, 255, 255)
    med = np_mod.median(px, axis=0)
    dist = np_mod.abs(px - med).sum(1)
    top = px[dist >= np_mod.quantile(dist, 0.85)]
    return tuple(int(v) for v in (top.mean(0) if len(top) else med))


def draw_text(frame, mask, text: str, colour, np_mod, pil_image_mod):
    """Draw text fitted to the mask's box (largest size that fits), slightly softened to sit in the video."""
    from PIL import ImageDraw, ImageFilter

    ys, xs = np_mod.nonzero(mask)
    if len(xs) == 0 or not text:
        return frame
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    lines = text.split("\\n") if "\\n" in text else text.split("\n")
    size = max(6, int(bh / max(1, len(lines)) * 0.8))
    layer = pil_image_mod.new("RGBA", (frame.shape[1], frame.shape[0]), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    while size > 6:
        font = _font(size)
        tw, th = d.multiline_textbbox((0, 0), "\n".join(lines), font=font)[2:]
        if tw <= bw * 0.95 and th <= bh * 0.95:
            break
        size = int(size * 0.9)
    font = _font(size)
    tw, th = d.multiline_textbbox((0, 0), "\n".join(lines), font=font)[2:]
    d.multiline_text((x0 + (bw - tw) / 2, y0 + (bh - th) / 2), "\n".join(lines), font=font, fill=(*colour, 255), align="center")
    layer = layer.filter(ImageFilter.GaussianBlur(0.6))
    a = np_mod.asarray(layer, dtype=np_mod.float32)
    alpha = a[..., 3:4] / 255.0
    return (frame.astype(np_mod.float32) * (1 - alpha) + a[..., :3] * alpha).round().astype(np_mod.uint8)


# ---------------------------------------------------------------- the edit
def run_region_edit(call_pipe, call_kwargs, src_frames, regions, frames_per_call: int, width: int, height: int,
                    np_mod, pil_image_mod, log=print, event=None, base_negative: str = "", overlap: int = 20):
    """src_frames: uint8 array T x H x W x 3 at width x height. Returns the edited frames (list of uint8)."""
    T = len(src_frames)
    out = [f.copy() for f in src_frames]
    masks_by_region = {}
    for r in regions:
        m0 = rasterize(r["shape"], width, height, np_mod, pil_image_mod)
        masks_by_region[r["id"]] = track_masks(src_frames, m0, r, np_mod)
    for gi, group in enumerate(group_passes(regions), start=1):
        span_s = min(r["start"] for r in group["regions"])
        span_e = max(r["end"] for r in group["regions"])
        frame_mask = {}
        for i in range(span_s, span_e + 1):
            m = np_mod.zeros((height, width), np_mod.uint8)
            for r in group["regions"]:
                if i in masks_by_region[r["id"]]:
                    m = np_mod.maximum(m, masks_by_region[r["id"]][i])
            frame_mask[i] = m
        box = crop_box(list(frame_mask.values()), width, height, width, height)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        prompt, neg_extra = pass_prompt(group)
        kw = dict(call_kwargs, prompt=prompt)
        if neg_extra:
            kw["negative_prompt"] = ", ".join(p for p in (base_negative, neg_extra) if p)
        wins = windows(span_s, span_e, frames_per_call, overlap)
        log(f"Region pass {gi}: {group['mode']} '{prompt[:60]}' on {len(group['regions'])} region(s), "
            f"frames {span_s}-{span_e}, crop {x1 - x0}x{y1 - y0} at ({x0},{y0}), {len(wins)} window(s).")
        for wi, (s, e, kept) in enumerate(wins, start=1):
            if event:
                event("stage", stage=f"editing region {gi}, part {wi} of {len(wins)}")
            vids, msks, alphas = [], [], []
            for j in range(frames_per_call):
                i = min(s + j, e)
                crop = out[i][y0:y1, x0:x1]
                mc = frame_mask[i][y0:y1, x0:x1]
                if j < kept or s + j > e:
                    mc = np_mod.zeros_like(mc)  # already edited, or padding: keep as-is
                img = pil_image_mod.fromarray(crop).resize((width, height), pil_image_mod.BICUBIC)
                mimg = pil_image_mod.fromarray(mc, "L").resize((width, height), pil_image_mod.NEAREST)
                ma = np_mod.asarray(mimg)
                grown = soft_alpha(ma, np_mod, pil_image_mod, feather_frac=0.0)[..., 0] > 0.01
                arr = np_mod.asarray(img).copy()
                arr[grown] = 127  # VACE reads grey as "fill this in"
                vids.append(pil_image_mod.fromarray(arr))
                msks.append(pil_image_mod.fromarray((grown * 255).astype(np_mod.uint8), "L"))
                alphas.append(mc)
            kw2 = dict(kw, video=vids, mask=msks, num_frames=frames_per_call, width=width, height=height)
            kw2.pop("image", None)
            res = call_pipe(kw2)
            gen = _frames_u8(res, np_mod, pil_image_mod)
            for j in range(kept, e - s + 1):
                i = s + j
                g = np_mod.asarray(pil_image_mod.fromarray(gen[j]).resize((x1 - x0, y1 - y0), pil_image_mod.BICUBIC))
                a = soft_alpha(frame_mask[i][y0:y1, x0:x1], np_mod, pil_image_mod)
                out[i][y0:y1, x0:x1] = paste(out[i][y0:y1, x0:x1], g, a, np_mod)
    for r in regions:  # exact text drawn with a font on top of the cleaned area
        if r["mode"] == "text" and not r["model_text"]:
            colour = text_colour(src_frames[r["frame"]], masks_by_region[r["id"]][r["frame"]], np_mod)
            for i, m in masks_by_region[r["id"]].items():
                out[i] = draw_text(out[i], m, r["instruction"], colour, np_mod, pil_image_mod)
    return out[:T]


def _frames_u8(result, np_mod, pil_image_mod):
    from .output import _result_frames, frames_to_uint8_list

    return frames_to_uint8_list(_result_frames(result), np_mod, pil_image_mod)
