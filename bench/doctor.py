#!/usr/bin/env python3
"""Ecto doctor: is it the GPU/environment, Ecto itself, the model, or the benchmark?

Runs checks from the bottom up and stops guessing:
  1. GPU state      - memory already in use, leftover processes (with their command lines)
  2. PyTorch/CUDA   - fp16 matmul speed, int8 matmul, attention, Triton + torch.compile
  3. Machine        - free RAM, disk, /tmp
  4. Ecto (tiny)    - a full Ecto run on a tiny random model ON THE GPU (no download): Ecto's own code path
  5. Ecto (real)    - optional (--real): 2 steps of the real model at full size
  6. Benchmark      - optional (--bench DIR): failed overnight rounds and their reasons

  python bench/doctor.py
  python bench/doctor.py --real --bench /kaggle/working/overnight

Verdict: the first failing layer is where the problem is.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "crates" / "ecto" / "src" / "engine" / "video_runner.py"
RESULTS = []


def report(layer, name, ok, detail="", hint=""):
    RESULTS.append((layer, name, ok, detail, hint))
    mark = {True: "PASS", False: "FAIL", None: "WARN"}[ok]
    print(f"[{mark}] {layer:<10} {name:<34} {detail}", flush=True)
    if hint and ok is not True:
        print(f"       -> {hint}", flush=True)


def sh(cmd, timeout=30):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception as exc:
        return f"ERR {exc}"


def check_gpu_state():
    q = sh(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,clocks.sm",
            "--format=csv,noheader,nounits"])
    if q.startswith("ERR") or not q:
        report("gpu", "nvidia-smi", False, q[:100], "No NVIDIA driver visible: is a GPU attached to this session?")
        return
    for line in q.splitlines():
        idx, name, used, total, util, temp, clk = [x.strip() for x in line.split(",")]
        busy = int(used) > 1500
        report("gpu", f"gpu{idx} {name}", None if busy else True,
               f"{used}/{total} MiB used, {util}% busy, {temp} C, {clk} MHz",
               "Memory already in use: another process holds this GPU (see below); results will be wrong.")
    procs = sh(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"])
    for line in [p for p in procs.splitlines() if p.strip()]:
        pid = line.split(",")[0].strip()
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(bytes([0]), b" ").decode()[:140]
        except Exception:
            cmd = "(not visible from here: probably this notebook's own kernel)"
        orphan = "video_runner.py" in cmd
        report("gpu", f"process {pid}", False if orphan else None, f"{line.split(',')[1].strip()}  {cmd}",
               "Leftover Ecto run: free it with  pkill -9 -f video_runner.py" if orphan else
               "If this is the notebook itself, restart the session to free the GPU.")


def check_torch():
    try:
        import torch
    except Exception as exc:
        report("torch", "import torch", False, str(exc)[:100], "PyTorch is not installed in this Python.")
        return None
    report("torch", "version", True, f"torch {torch.__version__}, CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        report("torch", "CUDA available", False, "torch.cuda.is_available() is False",
               "PyTorch can't see the GPU (CPU-only build or driver mismatch).")
        return torch
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        report("torch", f"cuda:{i}", True, f"{p.name}, sm_{p.major}{p.minor}, {p.total_memory / 2**30:.1f} GB")
    try:  # fp16 tensor cores
        a = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
        b = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
        for _ in range(2):
            a @ b
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(10):
            a @ b
        torch.cuda.synchronize()
        tf = 2 * 8192**3 * 10 / (time.perf_counter() - t) / 1e12
        slow = tf < 15  # a healthy T4 does ~25-45 TFLOPS here
        report("torch", "fp16 matmul (8192^2)", None if slow else True, f"{tf:.1f} TFLOPS",
               "Much slower than a healthy T4 (~25-45): GPU busy, throttled (hot/power) or shared.")
        del a, b
    except Exception as exc:
        report("torch", "fp16 matmul", False, str(exc).splitlines()[0][:100])
    try:  # int8 tensor cores (Ecto --quantize w8a8)
        x = torch.randint(-127, 127, (4096, 4096), device="cuda", dtype=torch.int8)
        torch._int_mm(x, x.t())
        torch.cuda.synchronize()
        report("torch", "int8 matmul (_int_mm)", True, "works")
    except Exception as exc:
        report("torch", "int8 matmul (_int_mm)", None, str(exc).splitlines()[0][:100], "--quantize w8a8 will stay fp16.")
    try:
        import torch.nn.functional as F

        q = torch.randn(1, 12, 14040, 128, device="cuda", dtype=torch.float16)
        F.scaled_dot_product_attention(q, q, q)
        torch.cuda.synchronize()
        t = time.perf_counter()
        F.scaled_dot_product_attention(q, q, q)
        torch.cuda.synchronize()
        report("torch", "attention (Wan 33-frame shape)", True, f"{(time.perf_counter() - t) * 1000:.0f} ms (T4 ~95 ms)")
        del q
    except Exception as exc:
        report("torch", "attention", False, str(exc).splitlines()[0][:100])
    try:
        import triton  # noqa: F401

        t = time.perf_counter()
        f = torch.compile(lambda x: (x * 2 + 1).relu())
        f(torch.randn(1024, device="cuda"))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        report("torch", "Triton + torch.compile", None if dt > 120 else True, f"triton {triton.__version__}, tiny compile {dt:.0f}s",
               "Compiling is very slow here; first runs with --compile will take minutes.")
    except Exception as exc:
        report("torch", "Triton + torch.compile", None, str(exc).splitlines()[0][:100],
               "No compile: Ecto runs uncompiled (slower) but works.")
    torch.cuda.empty_cache()
    return torch


def check_machine():
    try:
        avail = int([l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable")][0].split()[1]) / 2**20
        report("machine", "free RAM", None if avail < 12 else True, f"{avail:.1f} GB",
               "Under ~12 GB free: big models get killed while loading (Ecto then uses the int8 text encoder).")
    except Exception:
        pass
    for path in ("/tmp", str(Path.home()), "/kaggle/working"):
        if Path(path).exists():
            free = shutil.disk_usage(path).free / 2**30
            report("machine", f"disk {path}", None if free < 10 else True, f"{free:.0f} GB free",
                   "Low disk: downloads/compile caches may fail.")
    try:
        with tempfile.NamedTemporaryFile(dir=tempfile.gettempdir()):
            pass
        report("machine", "temp dir writable", True, tempfile.gettempdir())
    except Exception as exc:
        report("machine", "temp dir writable", False, str(exc)[:100], "Temp folder unusable: set TMPDIR to a writable disk.")


def check_ecto_tiny():
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        import runner_smoke as rs
    except Exception as exc:
        report("ecto", "tiny model setup", False, str(exc)[:100], "tests/runner_smoke.py missing: is the repo complete?")
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            rs.build_wan(tmp / "tiny-wan")
        except Exception as exc:
            report("ecto", "tiny model build", False, str(exc).splitlines()[0][:100], "diffusers/transformers install problem.")
            return
        out = tmp / "t.mp4"
        cmd = [sys.executable, str(RUNNER), "--model", str(tmp / "tiny-wan"), "--prompt", "a boat", "--frames", "9",
               "--steps", "4", "--width", "32", "--height", "32", "--output", str(out), "--cache", "fbc", "--compile", "off"]
        t = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        dt = time.perf_counter() - t
        line = next((l for l in p.stdout.splitlines() if l.startswith("ECTO_METRICS_JSON:")), None)
        if p.returncode == 0 and line and out.is_file():
            m = json.loads(line.split(":", 1)[1])["ecto"]
            report("ecto", "tiny model, full Ecto run", True, f"{dt:.0f}s on {m.get('attn')}, plan {m.get('memory_plan')}")
        else:
            tail = (p.stderr or p.stdout).strip().splitlines()[-6:]
            report("ecto", "tiny model, full Ecto run", False, "exit " + str(p.returncode),
                   "Ecto's own code fails here even on a tiny model -> an Ecto bug. Last lines:\n          "
                   + "\n          ".join(tail))


def check_ecto_real(model):
    out = Path(tempfile.gettempdir()) / "ecto_doctor_real.mp4"
    cmd = [sys.executable, str(RUNNER), "--model", model, "--prompt", "a boat on a calm sea", "--frames", "17",
           "--steps", "2", "--cache", "off", "--compile", "off", "--output", str(out), "--local-files-only"]
    t = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    line = next((l for l in p.stdout.splitlines() if l.startswith("ECTO_METRICS_JSON:")), None)
    if p.returncode == 0 and line:
        m = json.loads(line.split(":", 1)[1])["ecto"]
        report("model", f"real {model.split('/')[-1]}, 2 steps", True,
               f"{time.perf_counter() - t:.0f}s total, load {m.get('load_s')}s, denoise {m.get('denoise_s')}s, plan {m.get('memory_plan')}")
    else:
        tail = (p.stderr or p.stdout).strip().splitlines()[-8:]
        report("model", f"real {model.split('/')[-1]}, 2 steps", False, f"exit {p.returncode}",
               "Tiny run passed but the real model fails -> memory/model files. Last lines:\n          " + "\n          ".join(tail))


def check_bench(out_dir):
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        report("bench", "results folder", None, f"{out_dir} not found")
        return
    failed, ok = [], 0
    for f in sorted(out_dir.glob("*/*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if "error" in d and "serve_jobs" not in d:
            failed.append((f.parent.name + "/" + f.stem, d["error"]))
        else:
            ok += 1
    report("bench", "overnight rounds", True if not failed else None, f"{ok} OK, {len(failed)} failed")
    kinds = {}
    for name, err in failed:
        kind = ("GPU out of memory" if "OutOfMemory" in err or "out of memory" in err else
                "killed (system RAM)" if "signal 9" in err else "timeout" if "timeout" in err else "other")
        kinds.setdefault(kind, []).append(name)
        print(f"         {name}: {err[:130]}")
    if kinds.get("GPU out of memory") and any("process" in r[1] and r[2] is not True for r in RESULTS):
        print("       -> OOM rounds + GPU memory held by another process: likely the BENCHMARK ENVIRONMENT, not Ecto. "
              "Free the GPU, delete those .json files, re-run.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true", help="also run 2 steps of the real model (needs it downloaded)")
    ap.add_argument("--model", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    ap.add_argument("--bench", default="", help="overnight results folder to inspect")
    args = ap.parse_args()
    print("== Ecto doctor ==", flush=True)
    check_gpu_state()
    torch = check_torch()
    check_machine()
    check_ecto_tiny()
    if args.real:
        check_ecto_real(args.model)
    if args.bench:
        check_bench(args.bench)
    first = next((r for r in RESULTS if r[2] is False), None)
    print("\n== Verdict ==")
    if first is None:
        warn = [r for r in RESULTS if r[2] is None]
        print("Everything passed" + (f" ({len(warn)} warnings above)." if warn else ".") +
              " If the overnight benchmark still misbehaves, the problem is in that round's settings; "
              "paste the round's '--- last log lines ---' block.")
    else:
        where = {"gpu": "the GPU / leftover processes (environment)", "torch": "the PyTorch/CUDA install (environment)",
                 "machine": "the machine (RAM/disk)", "ecto": "ECTO'S CODE", "model": "the real model run (memory/files)",
                 "bench": "the benchmark rounds"}[first[0]]
        print(f"First failure: {first[1]} -> the problem is in {where}.")
    del torch
    return 0


if __name__ == "__main__":
    sys.exit(main())
