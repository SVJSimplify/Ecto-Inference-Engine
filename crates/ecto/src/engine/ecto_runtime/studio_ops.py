"""Studio's no-model finishing steps on finished clips: join clips into one video (Story) and Finish/Export
(smoother motion, sharpen, film grain, MP4/WebM/GIF, an optional soundtrack). ffmpeg only, except the sound."""

import json
import re
import subprocess
import time
from pathlib import Path

from .base import log
from .output import add_audio_mmaudio, resolve_ffmpeg_bin

MAX_CLIPS = 30


def _probe(ffmpeg_bin: str, path: str) -> dict:
    """Width, height, fps and length of a clip from ffmpeg's header read."""
    err = subprocess.run([ffmpeg_bin, "-hide_banner", "-i", str(path)], capture_output=True, text=True, timeout=30).stderr
    info = {"w": 0, "h": 0, "fps": 16.0, "dur": None}
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    if m:
        info["dur"] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    v = re.search(r"Video: .*?, (\d{2,5})x(\d{2,5})", err)
    if v:
        info["w"], info["h"] = int(v.group(1)), int(v.group(2))
    f = re.search(r"([\d.]+) fps", err)
    if f:
        info["fps"] = float(f.group(1))
    return info


def _as_list(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    s = str(value or "").strip()
    if not s:
        return []
    if s.startswith("["):
        return json.loads(s)
    return [p for p in s.split("|") if p.strip()]


def _ffmpeg(cmd, what: str):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{what} failed: " + ((proc.stderr or "").strip().splitlines() or ["ffmpeg error"])[-1])


def _need_ffmpeg(what: str) -> str:
    ffmpeg_bin = resolve_ffmpeg_bin()
    if not ffmpeg_bin:
        raise RuntimeError(f"{what} needs ffmpeg")
    return ffmpeg_bin


def stitch_plan(durations, cuts, transition: str, fade_s: float):
    """Per clip (start, end, length) after trimming, and the cross-fade offsets. Pure, for tests."""
    parts = []
    for i, dur in enumerate(durations):
        cut = cuts[i] if i < len(cuts) and cuts[i] else None
        s, e = (float(cut[0]), float(cut[1])) if cut else (0.0, float(dur or 0))
        if dur:
            e = min(e, float(dur))
        if e - s < 0.1:
            raise ValueError(f"Clip {i + 1}: pick a start and end at least 0.1 s apart.")
        parts.append((max(0.0, s), e, e - max(0.0, s)))
    offsets = []
    if transition == "fade" and len(parts) > 1:
        fade_s = max(0.1, min(fade_s, min(p[2] for p in parts) / 2))
        total = parts[0][2]
        for p in parts[1:]:
            offsets.append(round(total - fade_s, 3))
            total += p[2] - fade_s
    return parts, offsets, fade_s


def run_stitch_only(args) -> dict:
    """Joins clips, each optionally cut to START,END, into one video at the first clip's size and frame rate."""
    ffmpeg_bin = _need_ffmpeg("Joining clips")
    paths = [str(p) for p in _as_list(args.stitch_videos)]
    if not 2 <= len(paths) <= MAX_CLIPS:
        raise ValueError(f"Join 2 to {MAX_CLIPS} clips.")
    for p in paths:
        if not Path(p).exists():
            raise ValueError(f"A clip to join is no longer on this machine ({Path(p).name}).")
    cuts = _as_list(getattr(args, "stitch_cuts", "")) or []
    transition = getattr(args, "transition", "cut") or "cut"
    infos = [_probe(ffmpeg_bin, p) for p in paths]
    parts, offsets, fade_s = stitch_plan([i["dur"] for i in infos], cuts, transition, float(getattr(args, "transition_s", 0.5) or 0.5))
    w, h = infos[0]["w"] or 832, infos[0]["h"] or 480
    w, h = w - w % 2, h - h % 2
    fps = infos[0]["fps"] or 16.0
    cmd = [ffmpeg_bin, "-y", "-v", "error"]
    for p, (s, e, _) in zip(paths, parts):
        cmd += ["-ss", f"{s:.3f}", "-to", f"{e:.3f}", "-i", p]
    chains = [
        f"[{i}:v]fps={fps:g},scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
        f"setsar=1,format=yuv420p,settb=AVTB,setpts=PTS-STARTPTS[v{i}]"
        for i in range(len(paths))
    ]
    if offsets:
        last = "v0"
        for i, off in enumerate(offsets, start=1):
            out = f"x{i}"
            chains.append(f"[{last}][v{i}]xfade=transition=fade:duration={fade_s:.3f}:offset={off:.3f}[{out}]")
            last = out
    else:
        chains.append("".join(f"[v{i}]" for i in range(len(paths))) + f"concat=n={len(paths)}:v=1:a=0[x]")
        last = "x"
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd += ["-filter_complex", ";".join(chains), "-map", f"[{last}]", "-an", "-c:v", "libx264", "-crf", "16",
            "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    t0 = time.perf_counter()
    _ffmpeg(cmd, "Joining clips")
    length = sum(p[2] for p in parts) - fade_s * len(offsets)
    log(f"Joined {len(paths)} clips ({transition}) into {length:.1f} s in {time.perf_counter() - t0:.2f}s -> {out}")
    return {"mode": "stitch", "saved_path": str(out), "clips": len(paths), "seconds": round(length, 2),
            "transition": transition, "fps": fps, "width": w, "height": h}


def run_post_only(args) -> dict:
    """Finish and export a clip: smoother motion (motion-compensated frames), sharpen, grain, format, sound."""
    ffmpeg_bin = _need_ffmpeg("Finishing")
    src = str(args.post_video)
    if not Path(src).exists():
        raise ValueError(f"The clip to finish is no longer on this machine ({Path(src).name}).")
    info = _probe(ffmpeg_bin, src)
    fmt = (getattr(args, "export_format", "mp4") or "mp4").lower()
    if fmt not in ("mp4", "webm", "gif"):
        raise ValueError("Export as mp4, webm or gif.")
    factor = int(getattr(args, "interpolate", 1) or 1)
    sharpen = float(getattr(args, "sharpen", 0) or 0)
    grain = float(getattr(args, "grain", 0) or 0)
    filters = []
    fps = info["fps"] or 16.0
    if factor > 1:
        fps = fps * factor
        filters.append(f"minterpolate=fps={fps:g}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
    if sharpen > 0:
        filters.append(f"unsharp=5:5:{min(1.0, sharpen) * 1.5:.2f}")
    if grain > 0:
        filters.append(f"noise=alls={int(min(1.0, grain) * 20)}:allf=t")
    out = Path(args.output).with_suffix("." + fmt)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_bin, "-y", "-v", "error", "-i", src]
    if fmt == "gif":
        gif_fps = min(fps, 15)
        chain = ",".join(filters + [f"fps={gif_fps:g}", "scale='min(640,iw)':-2:flags=lanczos"])
        cmd += ["-filter_complex", f"[0:v]{chain},split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                "-loop", "0", str(out)]
    else:
        if filters:
            cmd += ["-vf", ",".join(filters)]
        if fmt == "webm":
            cmd += ["-c:v", "libvpx-vp9", "-crf", "32", "-b:v", "0", "-c:a", "libopus", str(out)]
        else:
            cmd += ["-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "copy",
                    "-movflags", "+faststart", str(out)]
    t0 = time.perf_counter()
    _ffmpeg(cmd, "Finishing")
    res = {"mode": "post", "saved_path": str(out), "format": fmt, "fps": fps, "interpolate": factor,
           "sharpen": sharpen, "grain": grain}
    if getattr(args, "audio", "off") == "mmaudio" and fmt != "gif":
        res["audio"] = add_audio_mmaudio(str(out), getattr(args, "audio_prompt", "") or args.prompt, info["dur"] or 5.0)
    log(f"Finished {Path(src).name} as {fmt} in {time.perf_counter() - t0:.2f}s -> {out}")
    return res
