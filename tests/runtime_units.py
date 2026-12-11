#!/usr/bin/env python3
"""Fast unit tests for the ecto_runtime package. No GPU, no model downloads; torch is only needed for a few.

Run: python tests/runtime_units.py
"""
import ast
import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "crates" / "ecto" / "src" / "engine"
sys.path.insert(0, str(ENGINE))

from ecto_runtime import MODULES  # noqa: E402

FAILS = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name, flush=True)
    if not ok:
        FAILS.append(name)


def mod(name):
    return importlib.import_module(f"ecto_runtime.{name}")


def test_package_layout():
    # Every module imports on its own, and module imports form no cycle.
    graph = {}
    for name in MODULES:
        mod(name)
        tree = ast.parse((ENGINE / "ecto_runtime" / f"{name}.py").read_text())
        graph[name] = {n.module for n in tree.body if isinstance(n, ast.ImportFrom) and n.level == 1}
    seen, stack = set(), set()

    def acyclic(n):
        if n in stack:
            return False
        if n in seen:
            return True
        stack.add(n)
        ok = all(acyclic(m) for m in graph[n])
        stack.discard(n)
        seen.add(n)
        return ok

    check("package: every module imports", True)
    check("package: no import cycles", all(acyclic(n) for n in MODULES))
    files = {p.stem for p in (ENGINE / "ecto_runtime").glob("*.py")} - {"__init__"}
    check("package: MODULES lists every file", files == set(MODULES))
    # The entry script still exposes every runtime name, as scripts that load it as a module expect.
    spec = importlib.util.spec_from_file_location("vr_entry", ENGINE / "video_runner.py")
    vr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vr)
    check("entry: exposes run_single_pass and main", callable(vr.run_single_pass) and callable(vr.main))
    check("entry: shares state with the package", vr.SERVE_STATE is mod("state").SERVE_STATE)
    check("state: pipe_cache exists before serve mode", mod("state").SERVE_STATE.get("pipe_cache") == {})


def test_loading():
    m = mod("loading")
    check("loading: snap_frames keeps 4k+1", [m.snap_frames(f, 4) for f in (1, 9, 10, 81, 83)] == [5, 9, 9, 81, 81])
    check("loading: snap_dim rounds down, never below the multiple", (m.snap_dim(481, 16), m.snap_dim(5, 16)) == (480, 16))
    args = NS(frame_trade=True, frames=81, interpolator="flow")
    m.resolve_frame_trade(args)
    check("loading: frame trade halves 81 to 41 and interpolates x2", (args.frames, args.interpolate) == (41, 2))
    again = NS(frame_trade=True, frames=41, _frame_traded=True, interpolator="flow")
    m.resolve_frame_trade(again)
    check("loading: frame trade applies once", again.frames == 41)


def test_base_and_memory():
    b, mem = mod("base"), mod("memory")
    check("base: every family has frame and size rules",
          all({"frame_mult", "res_mult", "pipelines"} <= set(s) for s in b.VIDEO_FAMILIES.values()))
    cpu = {"device": "cpu"}
    check("memory: CPU runs with no offload plan", mem.choose_memory_plan("auto", cpu, {"transformer": 3.0}, 1.0) == "none")
    gpu = {"device": "cuda", "free_vram_gb": 15.0}
    check("memory: everything fits -> none", mem.choose_memory_plan("auto", gpu, {"transformer": 3.0, "vae": 0.5}, 1.0) == "none")
    plan = mem.choose_memory_plan("auto", gpu, {"transformer": 3.0, "vae": 0.5, "text_encoder": 11.0}, 1.0)
    check("memory: big text encoder -> resident", plan == "resident")
    check("memory: explicit plan is kept", mem.choose_memory_plan("sequential", gpu, {"transformer": 1.0}, 1.0) == "sequential")


def test_guidance_and_text():
    g, te = mod("guidance"), mod("text_encoders")
    check("guidance: people prompt guards anatomy", "extra fingers" in g.auto_negative_prompt("a woman walking"))
    check("guidance: landscape keeps people out", "people" in g.auto_negative_prompt("a misty forest at dawn"))
    os.environ.pop("ECTO_GLOBAL_CACHE", None)
    check("text: prompt key ignores spacing", te._normalize_prompt_key("  a  cat \n") == "a cat")


def test_parallel_and_output():
    p, out, pipe = mod("parallel"), mod("output"), mod("pipeline")
    check("parallel: explicit devices", p.parse_parallel_devices(NS(parallel_devices="cuda:0, cuda:1"), {}) == ["cuda:0", "cuda:1"])
    check("parallel: one GPU -> none", p.parse_parallel_devices(NS(parallel_devices=""), {"device": "cuda", "gpu_count": 1}) == [])
    check("output: latents sit next to the clip", out.latents_path_for("/x/clip.mp4") == "/x/clip.latents.pt")
    check("pipeline: edit box is clamped", pipe.parse_vace_box("0.9,0.9,0.5,0.5") == (0.9, 0.9, 0.09999999999999998, 0.09999999999999998))
    try:
        pipe.parse_vace_box("1,2,3")
        check("pipeline: bad edit box is refused", False)
    except ValueError:
        check("pipeline: bad edit box is refused", True)


def test_cli():
    c = mod("cli")
    parser = c.build_parser()
    args = parser.parse_args(["--model", "m", "--prompt", "p"])
    check("cli: parser defaults parse", args.model == "m" and args.preset == "off")
    check("cli: every preset names valid options",
          all(hasattr(args, k) for spec in c.PRESETS.values() for k in spec))


def test_torch_parts():
    try:
        import torch
    except ImportError:
        print("SKIP torch tests (torch not installed)")
        return
    b = mod("base")
    hw_t4 = {"device": "cuda", "cc": (7, 5)}
    check("base: T4 gets fp16, never emulated bf16", b.pick_dtype(torch, hw_t4, "auto")[0] == torch.float16)
    check("base: CPU gets fp32", b.pick_dtype(torch, {"device": "cpu", "cc": (0, 0)}, "auto")[0] == torch.float32)
    check("base: A100 gets bf16", b.pick_dtype(torch, {"device": "cuda", "cc": (8, 0)}, "auto")[0] == torch.bfloat16)


if __name__ == "__main__":
    for t in (test_package_layout, test_loading, test_base_and_memory, test_guidance_and_text,
              test_parallel_and_output, test_cli, test_torch_parts):
        t()
    print(f"{len(FAILS)} failed" if FAILS else "all passed")
    sys.exit(1 if FAILS else 0)
