#!/usr/bin/env python3
"""Ecto against ComfyUI and Wan2GP on the same Kaggle GPUs (Wan 2.1 1.3B, Wan 2.2 5B and A14B).

Every engine gets the same prompt, negative prompt, size, frame count, steps, guidance, flow shift and seed.
Each engine runs one warm-up first, so "gen" excludes model loading; "load" is reported separately.
Quality: CLIP text score, temporal consistency and CLIP likeness to the suite's plain reference clip.

    python bench/rivals.py --suite wan21 --out /kaggle/working/rivals   # about 60 min
    python bench/rivals.py --suite wan22 --out /kaggle/working/rivals   # about 75 min

Known mismatches (reported in the results too): text encoder precision (Ecto int8, ComfyUI fp8 scaled,
Wan2GP its own default); ComfyUI and Wan2GP use one GPU, Ecto is shown on one and on two.
"""

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("a14b", HERE / "a14b_t4.py")
A14B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A14B)
PROMPT, NEG = A14B.PROMPTS[0], A14B.NEG

WAN21_HF = "Comfy-Org/Wan_2.1_ComfyUI_repackaged"
WAN22_HF = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
CAUSVID = ("Kijai/WanVideo_comfy", "Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors")
LORA_URL = "https://huggingface.co/{}/resolve/main/{}"

SUITES = {
    "wan21": dict(w=832, h=480, frames=33, steps=30, cfg=5.0, shift=3.0),
    "wan22": dict(w=832, h=480, frames=33, steps=30, cfg=5.0, shift=5.0),
}
RES = {"runs": {}, "mismatches": [], "errors": {}}
T0 = time.time()


def log(msg):
    print(f"[rivals {time.time() - T0:7.1f}s] {msg}", flush=True)


def sh(cmd, **kw):
    log("$ " + (cmd if isinstance(cmd, str) else " ".join(cmd))[:200])
    return subprocess.run(cmd, shell=isinstance(cmd, str), **kw)


class VramPeak:
    """Polls nvidia-smi; peak MB per GPU over the with-block (all processes)."""

    def __enter__(self):
        self.peak, self.stop = {}, threading.Event()
        self.t = threading.Thread(target=self._poll, daemon=True)
        self.t.start()
        return self

    def _poll(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                for line in out.strip().splitlines():
                    i, mb = (int(x) for x in line.split(","))
                    self.peak[i] = max(self.peak.get(i, 0), mb)
            except Exception:
                pass
            self.stop.wait(0.5)

    def __exit__(self, *_):
        self.stop.set()
        self.t.join()

    def gb(self):
        return [round(self.peak[i] / 1024, 2) for i in sorted(self.peak)]


def free_disk(*repos, wgp_ckpts=False):
    """Kaggle disk is small: drop model caches a later step no longer needs."""
    import shutil
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    for repo in repos:
        d = hub / ("models--" + repo.replace("/", "--"))
        if d.parent == hub and d.exists():
            shutil.rmtree(d, ignore_errors=True)
    if wgp_ckpts and (WGP / "ckpts").exists():
        shutil.rmtree(WGP / "ckpts", ignore_errors=True)
    log("disk: " + subprocess.run("df -h --output=avail,target / /tmp /kaggle/working | tail -n +2 | tr -s ' ' | "
                                  "tr '\\n' ';'", shell=True, capture_output=True, text=True).stdout)


def record(key, **row):
    RES["runs"][key] = row
    log(f"{key}: " + json.dumps({k: v for k, v in row.items() if k not in ("file", "cmd")}))
    (OUT / "rivals_results.json").write_text(json.dumps(RES, indent=2))


# ---------------------------------------------------------------- Ecto
def ecto(key, model, s, extra=(), runner=(), gpus="0"):
    """extra: `ecto run` flags; runner: runtime-only flags (passed after `--`)."""
    mp4 = OUT / f"{key}.mp4"
    cmd = ["ecto", "run", model, "--prompt", PROMPT, "--negative-prompt", NEG, "--width", str(s["w"]),
           "--height", str(s["h"]), "--frames", str(s["frames"]), "--steps", str(s["steps"]),
           "--guidance-scale", str(s["cfg"]), "--seed", "42", "--output", str(mp4), *extra]
    if runner:
        cmd += ["--", *runner]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus)
    t = time.time()
    with VramPeak() as vp:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    m = re.findall(r"ECTO_METRICS_JSON:(\{.*\})", p.stdout + p.stderr)
    if p.returncode or not m:
        RES["errors"][key] = (p.stdout + p.stderr)[-1500:]
        return record(key, engine="ecto", ok=False, wall_s=round(time.time() - t, 1), cmd=" ".join(cmd))
    e = json.loads(m[-1])["ecto"]
    record(key, engine="ecto", ok=True, load_s=e.get("load_s"), gen_s=e.get("gen_s"), peak_vram_gb=vp.gb(),
           file=str(mp4), cmd=" ".join(cmd))


def ecto_a14b():
    d = OUT / "ecto_a14b"
    with VramPeak() as vp:
        p = subprocess.run([sys.executable, str(HERE / "a14b_t4.py"), "--out", str(d), "--skip-reference",
                            "--skip-long", "--skip-ecto-baseline", "--pipeline", "0"], capture_output=True, text=True)
    m = re.findall(r"A14B_RESULTS (\{.*\})", p.stdout)
    if not m:
        RES["errors"]["ecto_a14b"] = (p.stdout + p.stderr)[-1500:]
        return record("ecto_a14b_4step", engine="ecto", ok=False)
    r = json.loads(m[-1])
    load = round(sum(v for k, v in r["load_s"].items() if k != "download_weights"), 1)
    for k, lab in (("fast_p1", "ecto_a14b_4step"), ("bneck_p1", "ecto_a14b_4step_halfres")):
        if k in r["runs"]:
            record(lab, engine="ecto", ok=True, load_s=load, gen_s=r["runs"][k]["total_s"],
                   peak_vram_gb=vp.gb(), file=str(d / f"{k}.mp4"))


# ---------------------------------------------------------------- ComfyUI
COMFY = Path("/tmp/ComfyUI")
# Kaggle's /tmp can stop accepting files after the big downloads (Wan2GP died on "No usable temporary
# directory" in Version 8), so every child process gets a temp folder on the working disk.
if os.path.isdir("/kaggle/working"):
    os.makedirs("/kaggle/working/tmp", exist_ok=True)
    os.environ["TMPDIR"] = "/kaggle/working/tmp"

CPY = "/tmp/comfy_env/bin/python"


def comfy_install(need_gguf):
    if not COMFY.exists():
        sh(f"git clone -q --depth 1 https://github.com/comfyanonymous/ComfyUI {COMFY} && git -C {COMFY} log --oneline -1")
        sh(f"pip -q install uv && uv venv -q /tmp/comfy_env --python {sys.executable} --system-site-packages")
        sh(f"grep -viE '^(torch|torchvision|torchaudio)([<>=~ ].*)?$' {COMFY}/requirements.txt > /tmp/comfy_req.txt && "
           f"env -u PYTHONPATH uv pip install -q --python {CPY} -r /tmp/comfy_req.txt")
    if need_gguf and not (COMFY / "custom_nodes/ComfyUI-GGUF").exists():
        sh(f"git clone -q --depth 1 https://github.com/city96/ComfyUI-GGUF {COMFY}/custom_nodes/ComfyUI-GGUF && "
           f"env -u PYTHONPATH uv pip install -q --python {CPY} gguf")


def comfy_link(kind, repo, filename):
    from huggingface_hub import hf_hub_download
    src = hf_hub_download(repo, filename)
    dst = COMFY / "models" / kind / Path(filename).name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.symlink_to(src)
    return dst.name


class Comfy:
    def __enter__(self):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["CUDA_VISIBLE_DEVICES"] = "0"
        self.log = open(OUT / "comfy_server.log", "w")
        self.p = subprocess.Popen([CPY, "main.py", "--listen", "127.0.0.1", "--port", "8188",
                                   "--disable-auto-launch", "--use-pytorch-cross-attention"],
                                  cwd=COMFY, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(240):
            try:
                urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=2)
                return self
            except Exception:
                time.sleep(1)
        raise RuntimeError("ComfyUI server did not start")

    def __exit__(self, *_):
        self.p.terminate()
        self.p.wait(30)
        self.log.close()

    def run(self, graph, timeout=3600):
        req = urllib.request.Request("http://127.0.0.1:8188/prompt", json.dumps({"prompt": graph}).encode(),
                                     {"Content-Type": "application/json"})
        pid = json.loads(urllib.request.urlopen(req).read())["prompt_id"]
        t = time.time()
        while time.time() - t < timeout:
            h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:8188/history/{pid}").read())
            if pid in h:
                st = h[pid].get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError(json.dumps(st.get("messages", []))[-800:])
                imgs = [i for o in h[pid]["outputs"].values() for i in o.get("images", [])]
                return time.time() - t, imgs
            time.sleep(1)
        raise TimeoutError("ComfyUI prompt timed out")


def comfy_graph(s, seed, prefix, unet, vae, latent="hunyuan", lora=None, steps=None, cfg=None, sampler="uni_pc"):
    te = comfy_link("text_encoders", WAN21_HF, "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors")
    g = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
         "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": te, "type": "wan"}},
         "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
         "4": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT, "clip": ["2", 0]}},
         "5": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["2", 0]}},
         "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": s["shift"]}},
         "8": {"class_type": "KSampler", "inputs": {
             "model": ["6", 0], "seed": seed, "steps": steps or s["steps"], "cfg": s["cfg"] if cfg is None else cfg,
             "sampler_name": sampler, "scheduler": "simple", "positive": ["4", 0], "negative": ["5", 0],
             "latent_image": ["7", 0], "denoise": 1.0}},
         "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
         "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": prefix}}}
    size = {"width": s["w"], "height": s["h"], "length": s["frames"], "batch_size": 1}
    g["7"] = ({"class_type": "EmptyHunyuanLatentVideo", "inputs": size} if latent == "hunyuan" else
              {"class_type": "Wan22ImageToVideoLatent", "inputs": {**size, "vae": ["3", 0]}})
    if lora:
        g["11"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": lora[0],
                                                                   "strength_model": lora[1]}}
        g["6"]["inputs"]["model"] = ["11", 0]
    return g


def comfy_a14b_graph(s, seed, prefix, high, low, lhigh, llow, vae):
    g = comfy_graph(s, seed, prefix, high, vae)
    g["1"] = {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": high}}
    g["12"] = {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": low}}
    g["11"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": lhigh, "strength_model": 1.0}}
    g["13"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["12", 0], "lora_name": llow, "strength_model": 1.0}}
    g["6"]["inputs"]["model"] = ["11", 0]
    g["16"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": ["13", 0], "shift": s["shift"]}}
    common = {"noise_seed": seed, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
              "positive": ["4", 0], "negative": ["5", 0]}
    g["8"] = {"class_type": "KSamplerAdvanced", "inputs": {
        **common, "model": ["6", 0], "add_noise": "enable", "latent_image": ["7", 0], "start_at_step": 0,
        "end_at_step": 2, "return_with_leftover_noise": "enable"}}
    g["18"] = {"class_type": "KSamplerAdvanced", "inputs": {
        **common, "model": ["16", 0], "add_noise": "disable", "latent_image": ["8", 0], "start_at_step": 2,
        "end_at_step": 10000, "return_with_leftover_noise": "disable"}}
    g["9"]["inputs"]["samples"] = ["18", 0]
    return g


def comfy_job(c, key, make_graph):
    """Warm-up (seed 43, includes loading) then the measured run (seed 42)."""
    try:
        with VramPeak() as vp:
            t_warm, _ = c.run(make_graph(43, key + "_warm"))
            t_gen, imgs = c.run(make_graph(42, key))
        frames_dir = COMFY / "output"
        files = [str(frames_dir / i.get("subfolder", "") / i["filename"]) for i in imgs]
        mp4 = OUT / f"{key}.mp4"
        import imageio.v3 as iio
        import numpy as np
        A14B.save_mp4([np.asarray(iio.imread(f))[..., :3] for f in sorted(files)], mp4)
        record(key, engine="comfyui", ok=True, load_s=round(t_warm - t_gen, 1), gen_s=round(t_gen, 1),
               peak_vram_gb=vp.gb(), file=str(mp4))
    except Exception as exc:
        RES["errors"][key] = f"{type(exc).__name__}: {str(exc)[:800]}"
        record(key, engine="comfyui", ok=False)


def comfy_suite(suite, s):
    comfy_install(suite == "wan22")
    with Comfy() as c:
        if suite == "wan21":
            unet = comfy_link("diffusion_models", WAN21_HF, "split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors")
            vae = comfy_link("vae", WAN21_HF, "split_files/vae/wan_2.1_vae.safetensors")
            cv = comfy_link("loras", *CAUSVID)
            comfy_job(c, "comfy_wan21_plain", lambda sd, pf: comfy_graph(s, sd, pf, unet, vae))
            comfy_job(c, "comfy_wan21_causvid8", lambda sd, pf: comfy_graph(s, sd, pf, unet, vae, lora=(cv, 0.95),
                                                                             steps=8, cfg=1.0))
        else:
            unet = comfy_link("diffusion_models", WAN22_HF, "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors")
            vae22 = comfy_link("vae", WAN22_HF, "split_files/vae/wan2.2_vae.safetensors")
            comfy_job(c, "comfy_wan22_5b_plain", lambda sd, pf: comfy_graph(s, sd, pf, unet, vae22, latent="wan22"))
            vae = comfy_link("vae", WAN21_HF, "split_files/vae/wan_2.1_vae.safetensors")
            hi = comfy_link("unet", A14B.GGUF_REPO, A14B.pick_gguf("high", "Q4_K_M"))
            lo = comfy_link("unet", A14B.GGUF_REPO, A14B.pick_gguf("low", "Q4_K_M"))
            lh = comfy_link("loras", A14B.LORA_REPO, A14B.LORA_FILES["high"])
            ll = comfy_link("loras", A14B.LORA_REPO, A14B.LORA_FILES["low"])
            comfy_job(c, "comfy_a14b_4step", lambda sd, pf: comfy_a14b_graph(s, sd, pf, hi, lo, lh, ll, vae))


# ---------------------------------------------------------------- Wan2GP
WGP = Path("/tmp/Wan2GP")
WPY = "/tmp/wgp_env/bin/python"
WGP_SCRIPT = r'''
import sys, os, time, json
from pathlib import Path
os.chdir("/tmp/Wan2GP"); sys.path.insert(0, "/tmp/Wan2GP")
from shared.api import init
cfg = json.loads(sys.argv[1])
session = init(root=Path("/tmp/Wan2GP"), output_dir=Path(cfg["out"]),
               cli_args=["--attention", "sdpa", "--profile", str(cfg["profile"])], console_output=False)
base = session.get_default_settings(cfg["model"])
base.update(cfg["base"])
out = []
for name, over in [("warmup", dict(num_inference_steps=2, video_length=17))] + cfg["runs"]:
    s = dict(base); s.update(over); t0 = time.time(); phases = {}; cur = None; tcur = t0
    job = session.submit_task(s)
    for ev in job.events.iter(timeout=0.5):
        if ev.kind == "progress" and ev.data.phase != cur:
            if cur: phases[cur] = phases.get(cur, 0) + ev.timestamp - tcur
            cur, tcur = ev.data.phase, ev.timestamp
    res = job.result(); t1 = time.time()
    if cur: phases[cur] = phases.get(cur, 0) + t1 - tcur
    out.append({"run": name, "ok": res.success, "total_s": round(t1 - t0, 1),
                "load_s": round(phases.get("loading_model", 0), 1),
                "phases": {k: round(v, 1) for k, v in phases.items()},
                "file": (res.generated_files or [None])[0], "errors": [str(e) for e in res.errors]})
    print("WGP_ROW " + json.dumps(out[-1]), flush=True)
'''


def wgp_install():
    if WGP.exists():
        return
    sh("apt-get -qq install -y libportaudio2 > /dev/null 2>&1 || true")
    sh(f"git clone -q --depth 1 https://github.com/deepbeepmeep/Wan2GP.git {WGP} && git -C {WGP} log --oneline -1")
    sh("pip -q install uv && rm -rf /tmp/wgp_env && uv venv -q /tmp/wgp_env --python 3.11")
    sh(f"env -u PYTHONPATH uv pip install -q --python {WPY} torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 "
       "--index-url https://download.pytorch.org/whl/cu128")
    sh(f"env -u PYTHONPATH uv pip install -q --python {WPY} -r {WGP}/requirements.txt")
    (Path("/tmp/wgp_bench.py")).write_text(WGP_SCRIPT)


def wgp(model, base, runs, profile=3, timeout=3600):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cfg = {"out": str(OUT / "wgp"), "model": model, "base": base, "runs": [[k, v] for k, v, _ in runs],
           "profile": profile}
    keys = {k: key for k, _, key in runs}
    with VramPeak() as vp:
        try:
            p = subprocess.run([WPY, "/tmp/wgp_bench.py", json.dumps(cfg)], env=env, capture_output=True,
                               text=True, timeout=timeout)
            text = p.stdout + p.stderr
        except subprocess.TimeoutExpired as exc:
            text = (exc.stdout or b"").decode(errors="ignore") + "\nTIMEOUT"
    rows = [json.loads(x[8:]) for x in text.splitlines() if x.startswith("WGP_ROW ")]
    load = next((r["load_s"] for r in rows if r["run"] == "warmup"), None)
    done = set()
    for r in rows:
        if r["run"] in keys:
            done.add(r["run"])
            key = keys[r["run"]]
            if not r["ok"]:
                RES["errors"][key] = "; ".join(r["errors"])[:800]
            record(key, engine="wan2gp", ok=r["ok"], load_s=load, gen_s=round(r["total_s"] - r["load_s"], 1),
                   peak_vram_gb=vp.gb(), file=r["file"])
    for k, key in keys.items():
        if k not in done:
            RES["errors"][key] = text[-1500:]
            record(key, engine="wan2gp", ok=False)


def wgp_suite(suite, s):
    wgp_install()
    base = dict(prompt=PROMPT, negative_prompt=NEG, resolution=f"{s['w']}x{s['h']}", video_length=s["frames"],
                num_inference_steps=s["steps"], seed=42, guidance_scale=s["cfg"], flow_shift=s["shift"])
    if suite == "wan21":
        wgp("t2v_1.3B", base, [
            ("plain", {}, "wgp_wan21_plain"),
            ("teacache x2", dict(skip_steps_cache_type="tea", skip_steps_multiplier=2.0), "wgp_wan21_teacache2"),
            ("causvid 8", dict(activated_loras=[LORA_URL.format(*CAUSVID)], loras_multipliers="0.95",
                               num_inference_steps=8, guidance_scale=1.0), "wgp_wan21_causvid8")])
    else:
        wgp("ti2v_2_2", base, [("plain", {}, "wgp_wan22_5b_plain")])
        loras = [LORA_URL.format(A14B.LORA_REPO, A14B.LORA_FILES[k]) for k in ("high", "low")]
        wgp("t2v_2_2", dict(base, num_inference_steps=4, guidance_scale=1.0, guidance2_scale=1.0),
            [("lightx2v 4", dict(activated_loras=loras, loras_multipliers="1;0 0;1"), "wgp_a14b_4step")],
            profile=4, timeout=2400)


# ---------------------------------------------------------------- Ecto suites
def ecto_suite(suite, s):
    if suite == "wan21":
        plain = ["--cache", "off", "--compile", "off", "--mode", "balanced"]
        ecto("ecto_wan21_plain", "wan-1.3b", s, plain)
        ecto("ecto_wan21_quality_1gpu", "wan-1.3b", s, ["--mode", "balanced"])
        ecto("ecto_wan21_quality_2gpu", "wan-1.3b", s, ["--mode", "max"], gpus="0,1")
        ecto("ecto_wan21_causvid8", "wan-1.3b", s, ["--preset", "fast", "--mode", "balanced"], ["--vae", "full"])
    else:
        ecto("ecto_wan22_5b_plain", "wan2.2-5b", s, ["--cache", "off", "--compile", "off", "--mode", "balanced"])
        ecto("ecto_wan22_5b_quality_1gpu", "wan2.2-5b", s, ["--mode", "balanced"])
        ecto("ecto_wan22_5b_quality_2gpu", "wan2.2-5b", s, ["--mode", "max"], gpus="0,1")
        ecto_a14b()


# ---------------------------------------------------------------- quality + table
def quality(suite):
    import imageio.v3 as iio
    import torch
    clip = A14B.Clip(torch)
    refs = {"wan21": "ecto_wan21_plain", "wan22": "ecto_wan22_5b_plain"}
    frames = {}
    for k, r in RES["runs"].items():
        if r.get("ok") and r.get("file") and Path(r["file"]).exists():
            frames[k] = [f for f in iio.imread(r["file"])][: SUITES[suite]["frames"]]
    for k, f in frames.items():
        ref_key = "ecto_a14b_4step" if "a14b" in k else refs[suite]
        ref = frames.get(ref_key) if k != ref_key else None
        RES["runs"][k]["quality"] = clip.report(f, PROMPT, ref)
        RES["runs"][k]["quality_ref"] = ref_key if ref is not None else None


def table():
    lines = ["| Run | Engine | GPUs used | Load s | Gen s (warm) | Peak VRAM GB | CLIP text | Likeness to ref |",
             "|---|---|---|---|---|---|---|---|"]
    for k, r in RES["runs"].items():
        q = r.get("quality", {})
        lines.append(f"| {k} | {r['engine']} | {'2' if '2gpu' in k or 'a14b' in k and r['engine'] == 'ecto' else '1'} "
                     f"| {r.get('load_s', '')} | {r.get('gen_s', 'failed') if r.get('ok') else 'failed'} "
                     f"| {r.get('peak_vram_gb', '')} | {q.get('clip_text_score', '')} "
                     f"| {q.get('clip_likeness_to_reference', '')} |")
    return "\n".join(lines)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=list(SUITES), required=True)
    ap.add_argument("--out", default="/kaggle/working/rivals")
    ap.add_argument("--engines", default="ecto,comfy,wgp")
    a = ap.parse_args()
    OUT = Path(a.out) / a.suite
    OUT.mkdir(parents=True, exist_ok=True)
    s = SUITES[a.suite]
    RES.update(suite=a.suite, settings=dict(s, seed=42, prompt=PROMPT, negative="Wan default (English)"))
    RES["mismatches"] = ["text encoder: Ecto int8 UMT5, ComfyUI fp8 scaled UMT5, Wan2GP its default",
                         "ComfyUI and Wan2GP run on one T4; Ecto shown on one and two",
                         "flow shift: each model's own default in Ecto (1.3B: 3, 5B: 5), set to match in ComfyUI and Wan2GP",
                         "sampler: UniPC for Ecto and Wan2GP, uni_pc + simple schedule for ComfyUI; A14B uses Euler "
                         "in all three"]
    steps = {"ecto": ecto_suite, "comfy": comfy_suite, "wgp": wgp_suite}
    after = {("wan22", "ecto"): ["Wan-AI/Wan2.2-TI2V-5B-Diffusers"],
             ("wan22", "comfy"): [WAN22_HF, A14B.GGUF_REPO], ("wan21", "comfy"): []}
    for name in a.engines.split(","):
        try:
            steps[name](a.suite, s)
        except Exception as exc:
            RES["errors"][name] = f"{type(exc).__name__}: {str(exc)[:800]}"
            log(f"ERROR {name}: {RES['errors'][name]}")
        free_disk(*after.get((a.suite, name), []), wgp_ckpts=name == "wgp")
    try:
        quality(a.suite)
    except Exception as exc:
        RES["errors"]["quality"] = f"{type(exc).__name__}: {str(exc)[:400]}"
    RES["table"] = table()
    (OUT / "rivals_results.json").write_text(json.dumps(RES, indent=2))
    print(RES["table"])
    print("RIVALS_RESULTS " + json.dumps(RES))


if __name__ == "__main__":
    main()
