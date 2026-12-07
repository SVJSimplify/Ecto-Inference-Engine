"""Ecto overnight benchmark: every feature, one command, resumable.

    python bench/overnight.py --out /kaggle/working/overnight            # ~7 h on Kaggle 2x T4
    python bench/overnight.py --out ... --stages A                       # one stage only
    python bench/overnight.py --out ... --skip-audio                     # skip MMAudio (CC-BY-NC weights)

Re-running the same command skips finished rounds, so a Kaggle restart only costs the round in flight.
Results: <out>/SUMMARY.md (tables per stage), <out>/<stage>/<round>.json and .mp4 per round.

Stages (each downloads its model once; older model caches are deleted when disk runs low):
  A  Wan2.1 T2V 1.3B: baselines, defaults, extrapolated skipping, int8 text encoder, presets, upscale,
     VRAM tiers (--vram-limit), interpolation, 81 frames, server mode, audio
  B  Wan2.2 TI2V-5B: text-to-video, image-to-video, extension, 2 GPUs, 8 GB tier
  C  Wan2.1 VACE 1.3B: low-VRAM image-to-video and extension
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "crates" / "ecto" / "src" / "engine" / "video_runner.py"
PROMPT = "A wooden sailboat crossing calm fjord waters at dawn, gentle waves, cinematic"
SERVE_PROMPTS = [
    "A golden retriever running fast through a sunny meadow, grass flying, tracking shot",
    "Close-up of human hands playing a grand piano, fingers pressing keys, soft light",
    "A crowded city street at night, neon signs, people walking, rain reflections",
]
BASE = ["--steps", "30", "--frames", "33", "--width", "832", "--height", "480", "--seed", "42", "--prompt-cache", "off"]
REF = ["--mode", "balanced", "--cache", "off", "--compile", "off"]

WAN13 = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
TI2V5 = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
VACE13 = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"

# (label, extra args, compare-to-reference). "{IMAGE}" becomes the stage-A first frame.
STAGES = {
    "A": (WAN13, [
        ("ref_plain_fp16vae", REF, False),
        ("stock_diffusers_fp32vae", ["--mode", "balanced", "--cache", "off", "--compile", "off", "--offload", "model", "--vae-precision", "fp32"], True),
        ("defaults_1gpu", ["--mode", "balanced"], True),
        ("defaults_2gpu", ["--mode", "max"], True),
        ("skip0.20_extrap1.0", ["--mode", "balanced", "--cache-threshold", "0.20", "--cache-extrapolate", "1.0"], True),
        ("skip0.25_extrap1.0", ["--mode", "balanced", "--cache-threshold", "0.25", "--cache-extrapolate", "1.0"], True),
        ("skip0.30_extrap1.0", ["--mode", "balanced", "--cache-threshold", "0.30", "--cache-extrapolate", "1.0"], True),
        ("skip0.20_extrap0.5", ["--mode", "balanced", "--cache-threshold", "0.20", "--cache-extrapolate", "0.5"], True),
        ("defaults_int8_text_encoder", ["--mode", "balanced", "--text-encoder", "int8"], True),
        ("preset_turbo", ["--mode", "balanced", "--preset", "turbo"], True),
        ("preset_fast", ["--mode", "balanced", "--preset", "fast"], True),
        ("preset_balanced_1gpu", ["--mode", "balanced", "--preset", "balanced"], True),
        ("preset_balanced_2gpu", ["--mode", "max", "--preset", "balanced"], True),
        ("defaults_half_size_esrgan", ["--mode", "balanced", "--upscale", "2"], True),
        ("vram12_defaults", ["--mode", "balanced", "--vram-limit", "12"], True),
        ("vram8_defaults", ["--mode", "balanced", "--vram-limit", "8"], True),
        ("vram6_defaults", ["--mode", "balanced", "--vram-limit", "6"], True),
        ("vram4_defaults", ["--mode", "balanced", "--vram-limit", "4"], True),
        ("vram4_turbo", ["--mode", "balanced", "--vram-limit", "4", "--preset", "turbo"], True),
        ("defaults_interp2_grain", ["--mode", "balanced", "--interpolate", "2", "--grain", "0.2"], False),
        ("defaults_81_frames", ["--mode", "balanced", "--frames", "81"], False),
        ("SERVE_balanced_x3", ["--mode", "balanced", "--preset", "balanced"], False),
        ("AUDIO_turbo_mmaudio", ["--mode", "balanced", "--preset", "turbo", "--audio", "mmaudio"], False),
        # Calibrated step skipping: calibrate on two OTHER prompts (not the test prompt), then measure.
        ("calibrate_prompt1", ["--mode", "balanced", "--cache", "calibrate", "--prompt", SERVE_PROMPTS[0]], False),
        ("calibrate_prompt2", ["--mode", "balanced", "--cache", "calibrate", "--prompt", SERVE_PROMPTS[1]], False),
        ("calibrated_0.10", ["--mode", "balanced", "--cache", "calibrated", "--cache-threshold", "0.10"], True),
        ("calibrated_0.15", ["--mode", "balanced", "--cache", "calibrated", "--cache-threshold", "0.15"], True),
        ("calibrated_0.20", ["--mode", "balanced", "--cache", "calibrated", "--cache-threshold", "0.20"], True),
        ("calibrated_0.30", ["--mode", "balanced", "--cache", "calibrated", "--cache-threshold", "0.30"], True),
        # Fewer steps.
        ("steps20_plain", ["--mode", "balanced", "--cache", "off", "--compile", "off", "--steps", "20"], True),
        ("steps20_defaults", ["--mode", "balanced", "--steps", "20"], True),
        ("steps20_calibrated_0.15", ["--mode", "balanced", "--steps", "20", "--cache", "calibrated", "--cache-threshold", "0.15"], True),
        # int8 math (w8a8) for the video model.
        ("w8a8_plain_eager", ["--mode", "balanced", "--cache", "off", "--compile", "off", "--quantize", "w8a8"], True),
        ("w8a8_plain_compiled", ["--mode", "balanced", "--cache", "off", "--compile", "default", "--quantize", "w8a8"], True),
        ("w8a8_defaults", ["--mode", "balanced", "--quantize", "w8a8"], True),
        ("w8a8_calibrated_0.15", ["--mode", "balanced", "--quantize", "w8a8", "--cache", "calibrated", "--cache-threshold", "0.15"], True),
        ("plain_compiled", ["--mode", "balanced", "--cache", "off", "--compile", "default"], True),
        # Compile now also covers the GPU-2 replica and low-VRAM streaming (re-measure those defaults).
        ("defaults_2gpu_v2", ["--mode", "max"], True),
        ("vram4_defaults_v2", ["--mode", "balanced", "--vram-limit", "4"], True),
        # Where the GPU time goes (3 profiled steps after warm-up).
        ("profile_plain", REF + ["--profile"], False),
        ("profile_defaults", ["--mode", "balanced", "--profile"], False),
        ("profile_w8a8", ["--mode", "balanced", "--quantize", "w8a8", "--profile"], False),
        # Few-step distilled students (StepBridge, non-commercial weights): 2 and 4 model passes in total.
        ("preset_lightning", ["--mode", "balanced", "--preset", "lightning"], True),
        ("preset_lightning4", ["--mode", "balanced", "--preset", "lightning4"], True),
        ("lightning_fullvae", ["--mode", "balanced", "--preset", "lightning", "--vae", "full"], True),
        ("lightning4_fullvae", ["--mode", "balanced", "--preset", "lightning4", "--vae", "full"], True),
        ("lightning_vram4", ["--mode", "balanced", "--preset", "lightning", "--vram-limit", "4"], True),
        # CUDA graphs (record the model once, replay it): plain and few-step.
        ("plain_cudagraphs", ["--mode", "balanced", "--cache", "off", "--compile", "reduce-overhead"], True),
        ("lightning4_cudagraphs", ["--mode", "balanced", "--preset", "lightning4", "--compile", "reduce-overhead"], True),
        # New methods (#1 low-res first, #2 draft+refine, #3 sparse attention, #5 static-token skip, #7 head pruning).
        ("coarse6_defaults", ["--mode", "balanced", "--coarse-steps", "6"], True),
        ("coarse2_lightning4", ["--mode", "balanced", "--preset", "lightning4", "--coarse-steps", "2"], True),
        ("refine2_lightning", ["--mode", "balanced", "--preset", "lightning", "--refine-steps", "2"], True),
        ("refine2_lightning_halfdraft", ["--mode", "balanced", "--preset", "lightning", "--refine-steps", "2",
                                         "--refine-draft-scale", "0.5"], True),
        ("sparse_local_defaults", ["--mode", "balanced", "--sparse-attn", "local"], True),
        ("sparse_learned_defaults", ["--mode", "balanced", "--sparse-attn", "learned"], True),
        ("sparse_local_81_frames", ["--mode", "balanced", "--frames", "81", "--sparse-attn", "local"], False),
        ("sparse_local_lightning4", ["--mode", "balanced", "--preset", "lightning4", "--sparse-attn", "local"], True),
        ("motion_merge_defaults", ["--mode", "balanced", "--motion-merge", "auto"], True),
        ("prune10_defaults", ["--mode", "balanced", "--prune-heads", "0.1"], True),
        ("profile_81_frames", ["--mode", "balanced", "--frames", "81", "--cache", "off", "--steps", "8", "--profile"], False),
    ]),
    "B": (TI2V5, [
        ("ref_plain_5b", REF, False),
        ("defaults_5b_1gpu", ["--mode", "balanced"], True),
        ("defaults_5b_2gpu", ["--mode", "max"], True),
        ("i2v_5b_defaults", ["--mode", "balanced", "--image", "{IMAGE}"], False),
        ("i2v_5b_extend1", ["--mode", "balanced", "--image", "{IMAGE}", "--extend", "1"], False),
        ("vram8_5b_defaults", ["--mode", "balanced", "--vram-limit", "8"], True),
        ("calibrate_5b_prompt1", ["--mode", "balanced", "--cache", "calibrate", "--prompt", SERVE_PROMPTS[0]], False),
        ("calibrated_5b_0.15", ["--mode", "balanced", "--cache", "calibrated", "--cache-threshold", "0.15"], True),
        ("w8a8_5b_defaults", ["--mode", "balanced", "--quantize", "w8a8"], True),
    ]),
    "C": (VACE13, [
        ("vace_i2v_defaults", ["--mode", "balanced", "--image", "{IMAGE}"], False),
        ("vace_i2v_extend2", ["--mode", "balanced", "--image", "{IMAGE}", "--extend", "2"], False),
        ("vace_i2v_vram6", ["--mode", "balanced", "--image", "{IMAGE}", "--vram-limit", "6"], False),
    ]),
}


def base_for(extra):
    """Presets choose their own step count (e.g. 8 for CausVid), so don't pin --steps for them."""
    if "--preset" in extra:
        out, skip = [], False
        for a in BASE:
            if skip:
                skip = False
                continue
            if a == "--steps":
                skip = True
                continue
            out.append(a)
        return out
    return BASE


def log(msg):
    print(f"[overnight {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def free_disk_gb(path="/"):
    return shutil.disk_usage(path).free / 1024**3


def hf_cache_dir(repo):
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    return root / ("models--" + repo.replace("/", "--"))


def make_room(keep_repo, need_gb=45.0):
    if free_disk_gb() >= need_gb:
        return
    for _, (repo, _) in STAGES.items():
        if repo != keep_repo and hf_cache_dir(repo).exists():
            log(f"Low disk ({free_disk_gb():.0f} GB free): deleting cached {repo}")
            shutil.rmtree(hf_cache_dir(repo), ignore_errors=True)
    te8 = Path(os.environ.get("ECTO_HOME", Path.home() / ".ecto")) / "cache" / "te_int8"
    if free_disk_gb() < need_gb and te8.exists():
        shutil.rmtree(te8, ignore_errors=True)


def ssim_pct(a_path, b_path):
    try:
        import imageio.v3 as iio
        import numpy as np
        from skimage.metrics import structural_similarity as ssim
    except Exception:
        return None
    try:
        A, B = iio.imread(a_path), iio.imread(b_path)
        if A.shape != B.shape:
            return None
        idx = range(0, len(A), 2)
        return round(100 * float(np.mean([ssim(A[i], B[i], channel_axis=2, data_range=255) for i in idx])), 2)
    except Exception:
        return None


def round_env(stage_dir):
    """Private temp dir on the big output disk (a full /tmp broke vace_i2v_vram6)."""
    tmp = stage_dir.parent / "tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    return {**os.environ, "TMPDIR": str(tmp), "TEMP": str(tmp), "TMP": str(tmp)}


def gpu_check(label):
    """Before a round, the GPUs must be (nearly) empty: memory held by another process silently pushes Ecto
    onto slower memory plans and records wrong numbers. Wait a bit for it to clear, else stop the benchmark."""
    for attempt in range(7):  # ~3 minutes
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20).stdout
        except Exception:
            break
        busy = [l.strip() for l in q.splitlines() if l.strip() and int(l.split(",")[1]) > 1500]
        if not busy:
            break
        procs = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=20).stdout.strip()
        if attempt < 6:
            log(f"{label}: GPU memory in use by another process (gpu,MiB: {busy}); waiting 30 s ... [{procs}]")
            time.sleep(30)
            continue
        cmds = []
        for line in procs.splitlines():
            pid = line.split(",")[0].strip()
            try:
                cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(bytes([0]), b" ").decode()[:120]
                cmds.append(f"{pid}: {cmdline}")
            except Exception:
                cmds.append(pid)
        log(f"STOPPED: GPU memory is still held by another process, so results would be wrong.\n"
            f"  Holders: {cmds}\n"
            f"  If it is a leftover Ecto run (video_runner.py), free it with:  !pkill -9 -f video_runner.py\n"
            f"  If it is this notebook itself, restart the session. Then run the benchmark again (it resumes).")
        sys.exit(3)
    try:
        log_free = shutil.disk_usage("/tmp").free / 1024**3
        if log_free < 5:
            log(f"{label}: WARNING /tmp has only {log_free:.1f} GB free")
    except Exception:
        pass
    try:
        log_free = shutil.disk_usage("/tmp").free / 1024**3
        if log_free < 5:
            log(f"{label}: WARNING /tmp has only {log_free:.1f} GB free")
    except Exception:
        pass


def _wait_round(proc, t0, timeout, log_path, label):
    next_beat = t0 + 300
    while proc.poll() is None:
        time.sleep(5)
        if time.time() - t0 > timeout:
            kill_group(proc)
            proc.wait()
            return
        if time.time() >= next_beat:  # heartbeat so long rounds don't look stuck
            next_beat += 300
            last = [l for l in log_path.read_text(errors="replace").splitlines() if l.strip()][-1:] or ["(no output yet)"]
            log(f"{label}: still running, {(time.time() - t0) / 60:.0f} min — {last[0][-140:]}")


def kill_group(proc):
    """Kill everything the round started (helpers can outlive a killed runner and keep GPU memory)."""
    try:
        os.killpg(proc.pid, 9)
    except Exception:
        pass


def run_round(stage_dir, model, label, extra, timeout):
    out_mp4, out_json = stage_dir / f"{label}.mp4", stage_dir / f"{label}.json"
    cmd = [sys.executable, "-u", str(RUNNER), "--model", model, "--prompt", PROMPT, *base_for(extra), *extra,
           "--output", str(out_mp4), "--metrics-json", str(out_json)]
    t0 = time.time()
    log_path = stage_dir / f"{label}.log"
    gpu_check(label)
    log(f"{label}: started (live log: {log_path})")
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=round_env(stage_dir), start_new_session=True)
        try:
            _wait_round(proc, t0, timeout, log_path, label)
        except BaseException:
            # Stopped cell / Ctrl-C / error: the round is in its own process session, so the interrupt
            # does not reach it -- kill it or it keeps the GPU busy after we are gone.
            kill_group(proc)
            raise
        timed_out = proc.returncode is not None and proc.returncode < 0 and (time.time() - t0) > timeout
    kill_group(proc)
    tail = log_path.read_text(errors="replace")[-12000:]
    ok = not timed_out and proc.returncode == 0 and out_json.is_file()
    if timed_out:
        tail = f"timeout after {timeout}s\n" + tail[-1500:]
    if not ok:
        reason = tail.strip().splitlines()[-1] if tail.strip() else "failed"
        if timed_out:
            reason = f"timeout after {timeout}s"
        elif proc.returncode and proc.returncode < 0:
            reason = f"killed by signal {-proc.returncode} (likely out of system RAM) — " + reason
        out_json.write_text(json.dumps({"error": reason, "log_tail": tail}))
        # Show the cause right here so nobody has to dig for the log file.
        lines = tail.splitlines()
        dbg = [l for l in lines if "[debug]" in l and "summary" not in l][-12:]
        log(f"{label}: --- last log lines ---\n" + "\n".join(lines[-15:]))
        if dbg:
            log(f"{label}: --- debug lines ---\n" + "\n".join(dbg))
    log(f"{label}: {'OK' if ok else 'FAILED'} in {time.time() - t0:.0f}s")


def run_serve(stage_dir, model, label, extra, timeout):
    """Server mode: 3 different prompts through one process (model + text encoder stay loaded)."""
    jobs = "".join(json.dumps({"prompt": p, "seed": 42 + i, "output": str(stage_dir / f"{label}_{i}.mp4"),
                               "metrics_json": str(stage_dir / f"{label}_{i}.json")}) + "\n" for i, p in enumerate(SERVE_PROMPTS))
    cmd = [sys.executable, "-u", str(RUNNER), "--model", model, "--prompt", PROMPT, *base_for(extra), *extra, "--serve",
           "--output", str(stage_dir / "_unused.mp4")]
    t0 = time.time()
    try:
        gpu_check(label)
        r = subprocess.run(cmd, input=jobs + "quit\n", capture_output=True, text=True, timeout=timeout, env=round_env(stage_dir))
        out = r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:
        out = str(e.stdout or "") + "\ntimeout"
    walls = [json.loads(l.split(" ", 1)[1])["wall_s"] for l in out.splitlines() if l.startswith("ECTO_JOB_DONE ")]
    res = {"serve_jobs": len(walls), "job_wall_s": walls, "process_wall_s": round(time.time() - t0, 1)}
    if len(walls) < len(SERVE_PROMPTS):
        res["error"] = "not all serve jobs finished"
    (stage_dir / f"{label}.json").write_text(json.dumps(res))
    (stage_dir / f"{label}.log").write_text(out[-4000:])
    log(f"{label}: {len(walls)} jobs, per-job wall {walls}")


def summarize(out, final=False):
    lines = ["# Ecto overnight benchmark", "",
             f"Prompt: {PROMPT!r}; 832x480, 33 frames, 30 steps, seed 42. Times exclude model loading.", ""]
    for stage, (model, rounds) in STAGES.items():
        sd = out / stage
        if not sd.exists():
            continue
        ref = sd / f"{rounds[0][0]}.mp4"
        lines += [f"## Stage {stage}: {model}", "",
                  "| round | total s | text s | denoise s | decode s | frames | similarity % | peak VRAM MB | notes |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for label, _, compare in rounds:
            f = sd / f"{label}.json"
            if not f.is_file():
                continue
            d = json.loads(f.read_text())
            if "error" in d and "serve_jobs" not in d:
                lines.append(f"| {label} | – | – | – | – | – | – | – | FAILED: {d['error'][:120]} |")
                continue
            if "serve_jobs" in d:
                lines.append(f"| {label} | per job: {d['job_wall_s']} | – | – | – | – | – | – | one process, {d['serve_jobs']} jobs, {d['process_wall_s']} s incl. load |")
                continue
            m = d.get("ecto") or {}
            sim = ssim_pct(ref, sd / f"{label}.mp4") if compare and ref.is_file() else None
            notes = []
            for key in ("upscale", "post", "audio", "text_encoder", "vram_limit_gb", "cache", "step_skip", "quantize", "compile", "steps",
                        "phases", "sparse_attn", "head_pruning", "motion_merge", "lora"):
                if m.get(key):
                    v = m[key]
                    if key == "profile" or (isinstance(v, dict) and "attention_pct" in v):
                        continue
                    notes.append(f"{key}={json.dumps(v) if isinstance(v, dict) else v}")
            pr = m.get("profile")
            if pr:
                notes.insert(0, f"PROFILE attention {pr['attention_pct']}% / matmul {pr['matmul_pct']}% / other {pr['other_pct']}% / copy {pr['copy_pct']}%")
            lines.append(f"| {label} | {m.get('gen_s')} | {m.get('text_encode_s')} | {m.get('denoise_s')} | {m.get('vae_decode_s')} | "
                         f"{m.get('frames')} | {sim if sim is not None else '–'} | {m.get('peak_vram_mb')} | {'; '.join(notes)[:300]} |")
        lines.append("")
    (out / "SUMMARY.md").write_text("\n".join(lines))
    if final:
        print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="/kaggle/working/overnight")
    p.add_argument("--stages", default="ABC")
    p.add_argument("--skip-audio", action="store_true")
    p.add_argument("--round-timeout", type=int, default=3600)
    p.add_argument("--models", default="", help=argparse.SUPPRESS)  # testing: A=path,B=path,C=path
    p.add_argument("--base", default="", help=argparse.SUPPRESS)  # testing: replaces the size/steps args
    args = p.parse_args()
    global BASE
    if args.base:
        BASE = args.base.split()
    for pair in filter(None, args.models.split(",")):
        k, v = pair.split("=", 1)
        STAGES[k] = (v, STAGES[k][1])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    image = out / "input_first_frame.png"
    for stage in args.stages.upper():
        model, rounds = STAGES[stage]
        sd = out / stage
        sd.mkdir(exist_ok=True)
        make_room(model)
        log(f"=== Stage {stage}: {model} ({len(rounds)} rounds, {free_disk_gb():.0f} GB disk free) ===")
        for label, extra, _ in rounds:
            if (sd / f"{label}.json").is_file() and "error" not in json.loads((sd / f"{label}.json").read_text()):
                log(f"{label}: done earlier, skipping")
                continue
            if label.startswith("AUDIO") and args.skip_audio:
                continue
            if "{IMAGE}" in extra and not image.is_file():
                log(f"{label}: needs stage A's first frame ({image}); run stage A first")
                continue
            extra = [str(image) if a == "{IMAGE}" else a for a in extra]
            if label.startswith("SERVE"):
                run_serve(sd, model, label, extra, args.round_timeout)
            else:
                run_round(sd, model, label, extra, args.round_timeout)
            if stage == "A" and label == rounds[0][0] and not image.is_file() and (sd / f"{label}.mp4").is_file():
                import imageio.v3 as iio

                iio.imwrite(image, iio.imread(sd / f"{label}.mp4")[0])
                log(f"Saved image-to-video input: {image}")
            summarize(out)
    summarize(out, final=True)
    log(f"Finished. Summary: {out / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
