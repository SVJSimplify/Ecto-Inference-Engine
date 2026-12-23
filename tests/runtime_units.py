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


def test_runtime_embedded():
    # The Rust binary writes the runtime from an embedded file list; a module missing there breaks every run.
    import re
    rt = ROOT / "crates/ecto/src/engine/ecto_runtime"
    rs = (ROOT / "crates/ecto/src/engine/video_engine.rs").read_text()
    listed = set(re.findall(r'\("([\w.]+\.py)", include_str!', rs))
    missing = sorted(p.name for p in rt.glob("*.py") if p.name not in listed)
    assert not missing, f"not embedded in video_engine.rs: {missing}"
    print("PASS runtime: every module is embedded in the binary")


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


def test_catalog():
    import tempfile

    cat = mod("catalog")
    t4 = {"device": "cuda", "name": "Tesla T4", "total_vram_gb": 14.6}
    check("catalog: aliases and repos resolve", cat.catalog_entry("WAN-1.3B")["repo"] == "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
          and cat.catalog_entry("kandinskylab/Kandinsky-5.0-T2V-Lite-sft-5s-Diffusers")["family"] == "kandinsky5")
    check("catalog: unknown models pass through", cat.apply_catalog(NS(model="/my/local/model"), t4) is None)
    families = set(mod("base").VIDEO_FAMILIES) | {"minimax"}
    check("catalog: every family is known to the runtime", all(e["family"] in families for e in cat.load_catalog()))

    def refused(fn):
        try:
            fn()
        except SystemExit as exc:
            return str(exc)
        return ""

    with tempfile.TemporaryDirectory() as home:
        os.environ["ECTO_HOME"] = home
        msg = refused(lambda: cat.apply_catalog(NS(model="ltx-2.5", accept_licence=False), t4))
        check("catalog: licence must be accepted first", "--accept-licence" in msg)
        msg = refused(lambda: cat.apply_catalog(NS(model="ltx-2.5", accept_licence=True), t4))
        check("catalog: T4 gets a clear memory error", "24 GB" in msg and "wan-1.3b" in msg)
        check("catalog: acceptance is remembered", "Lightricks/LTX-2.5-Diffusers" in (Path(home) / "licences.json").read_text())
        check("catalog: not-runnable models are refused", "isn't supported" in refused(lambda: cat.apply_catalog(NS(model="minimax-h3"), t4)))
        args = NS(model="kandinsky5-lite", accept_licence=False, cache="fbc", compile="auto", attn="auto", parallel_mode="auto")
        cat.apply_catalog(args, t4)
        check("catalog: new families run plain", (args.cache, args.compile, args.attn, args.parallel_mode) == ("off", "off", "sdpa", "single"))
        args = NS(model="wan-1.3b", cache="fbc")
        cat.apply_catalog(args, t4)
        check("catalog: checked families keep their speedups", args.cache == "fbc")
        os.environ.pop("ECTO_HOME")
    try:
        import numpy as np
    except ImportError:
        print("SKIP audio test (numpy not installed)")
        return
    pcm = mod("output").audio_to_pcm16(np.array([[0.0, 0.5, 2.0], [0.0, -0.5, -2.0]], dtype=np.float32), np)
    check("output: stereo audio becomes int16 samples x channels", pcm.shape == (3, 2) and pcm[2, 0] == 32767 and pcm[2, 1] == -32767)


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

    pr = mod("profile")

    class Den(torch.nn.Module):
        def forward(self, hidden_states=None, timestep=None, return_dict=False):
            return (hidden_states * 2 + timestep.view(-1, 1),)

    den = Den()
    cut = pr.CfgCutWrapper(torch, den)
    cut.install()
    hs, ts = torch.tensor([[1.0], [10.0]]), torch.tensor([0.0, 0.5])
    full = den.forward(hidden_states=hs, timestep=ts)[0]
    cut.active = True
    halved = den.forward(hidden_states=hs, timestep=ts)[0]
    check("profile: guidance cut runs only the conditional half of a batched call",
          full.flatten().tolist() == [2.0, 20.5] and halved.flatten().tolist() == [20.5, 20.5] and cut.halved_calls == 1)
    check("profile: guidance cut leaves batch-1 calls alone", den.forward(hidden_states=hs[:1], timestep=ts[:1])[0].item() == 2.0)

    class Batched:
        def __call__(self, prompt="", guidance_scale=3.0):
            latents = None
            return torch.cat([latents] * 2)

    class Dynamic:
        def __call__(self, prompt="", guidance_scale=6.0, use_dynamic_cfg=False):
            return None

    class Sequential:
        def __call__(self, prompt="", guidance_scale=5.0):
            return None

    class NoCfg:
        def __call__(self, prompt=""):
            return None

    check("profile: guidance styles (batched, dynamic, sequential, none)",
          [pr.guidance_style(c()) for c in (Batched, Dynamic, Sequential, NoCfg)] == ["batched", "dynamic", "sequential", "none"])


def test_long_video():
    import numpy as np
    lv = mod("long_video")
    check("long: prompts split, repeat last, @-free", lv.parse_chunk_prompts("a | | c", "base", 5) == ["a", "base", "c", "c", "c"])
    check("long: no spec = base prompt", lv.parse_chunk_prompts("", "base", 2) == ["base", "base"])
    check("long: 60 s at 16 fps, 81 frames, 1 kept = 12 chunks after the first", lv.extra_chunks_for(60, 81, 1, 16) == 11)
    check("long: VACE overlap", lv.chunk_kept_estimate(81, False) == 20 and lv.chunk_kept_estimate(81, True) == 1)
    rng = np.random.default_rng(0)
    first = [rng.integers(80, 120, (8, 8, 3), dtype=np.uint8) for _ in range(9)]
    j = lv.ChunkJoiner(first, np, drift_guard=1.0)
    shifted = [np.clip(f.astype(int) + 60, 0, 255).astype(np.uint8) for f in rng.integers(80, 120, (9, 8, 8, 3), dtype=np.uint8)]
    added = j.add(shifted, kept=2)
    check("long: join length", added == 7 and len(j.frames) == 16 and len(j.chunk(1)) == 7)
    drift = abs(float(np.mean(j.frames[-1])) - float(np.mean(first[0])))
    check("long: drift guard pulls colour back", drift < 10)
    check("long: overlap is a blend", j.frames[7].dtype == np.uint8 and not np.array_equal(j.frames[7], first[7]))


def test_region_edit():
    import numpy as np
    from PIL import Image
    re_ = mod("region_edit")
    regs = re_.parse_regions(json_regions(), 33)
    check("region: parse + clamp", regs[0]["start"] == 0 and regs[0]["end"] == 32 and regs[1]["mode"] == "text")
    m = re_.rasterize({"type": "ellipse", "x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5}, 64, 32, np, Image)
    check("region: ellipse mask", 0.15 < (m > 0).mean() < 0.25)
    b = re_.rasterize({"type": "brush", "size": 0.1, "strokes": [[[0.1, 0.5], [0.9, 0.5]]]}, 64, 32, np, Image)
    check("region: brush mask", (b[16] > 0).sum() > 40 and (b[0] > 0).sum() == 0)
    # a bright square moving right 2 px per frame: the tracked mask must follow it
    frames = np.zeros((6, 48, 64, 3), np.uint8)
    for t in range(6):
        frames[t, 16:32, 10 + 2 * t:26 + 2 * t] = 220
    m0 = re_.rasterize({"type": "rect", "x": 10 / 64, "y": 16 / 48, "w": 16 / 64, "h": 16 / 48}, 64, 48, np, Image)
    tr = re_.track_masks(frames, m0, {"frame": 0, "start": 0, "end": 5, "track": "flow"}, np)
    cx = lambda mk: np.nonzero(mk)[1].mean()  # noqa: E731
    check("region: flow track follows motion", len(tr) == 6 and cx(tr[5]) - cx(tr[0]) > 5)
    box = re_.crop_box([m0], 64, 48, 64, 48)
    check("region: crop keeps aspect, max 2x", box is not None and abs((box[2] - box[0]) / (box[3] - box[1]) - 64 / 48) < 0.1
          and box[2] - box[0] >= 32)
    check("region: windows overlap", re_.windows(0, 100, 81, 20) == [(0, 80, 0), (61, 100, 20)])
    g = re_.group_passes(regs + [dict(regs[0], id=9)])
    check("region: same instruction shares a pass", len(g) == 2 and len(g[0]["regions"]) == 2 and g[1]["mode"] == "remove")
    calls = []

    def fake_pipe(kw):
        calls.append(kw)
        return NS(frames=[[np.full((48, 64, 3), 30, np.uint8) for _ in range(kw["num_frames"])]])

    src = np.full((10, 48, 64, 3), 200, np.uint8)
    one = [dict(regs[0], end=9)]
    one[0]["shape"] = {"type": "rect", "x": 0.0, "y": 0.0, "w": 0.25, "h": 0.25}
    out = re_.run_region_edit(fake_pipe, {"prompt": "x"}, src, one, 8, 64, 48, np, Image, log=lambda *_: None)
    check("region: only the region changes", len(out) == 10 and out[3][2, 2].max() < 100
          and (out[3][40:, 40:] == 200).all() and len(calls) == 2)
    t = re_.draw_text(np.zeros((48, 64, 3), np.uint8), m0, "HI", (255, 255, 255), np, Image)
    check("region: text drawn inside the box", t[16:32, 10:26].max() > 100 and t[40:, :].max() == 0)


def test_studio_ops():
    so = importlib.import_module("ecto_runtime.studio_ops")
    parts, offs, f = so.stitch_plan([5.0, 3.0, 4.0], [[1, 3], None], "fade", 0.5)
    check("stitch: cuts and lengths", [p[2] for p in parts] == [2.0, 3.0, 4.0])
    check("stitch: fade offsets", offs == [1.5, 4.0] and f == 0.5)
    check("stitch: cut has no offsets", so.stitch_plan([2.0, 2.0], [], "cut", 0.5)[1] == [])
    check("stitch: list parsing", so._as_list("a|b") == ["a", "b"] and so._as_list('["x"]') == ["x"])
    try:
        so.stitch_plan([2.0], [[1, 1.05]], "cut", 0.5)
        check("stitch: too short refused", False)
    except ValueError:
        check("stitch: too short refused", True)


def test_ready_setup():
    import torch
    st, mem = mod("state"), mod("memory")
    st.SERVE_STATE["active"] = True
    base = dict(prompt="a", negative_prompt="", seed=1, output="a.mp4", cache="off", steps=3, _te_variant="int8")
    key = st.ready_key("ecto", NS(**base))
    check("ready: prompt, seed and output don't matter", key == st.ready_key("ecto", NS(**dict(base, prompt="b", seed=2, output="b.mp4"))))
    check("ready: other settings do", key != st.ready_key("ecto", NS(**dict(base, steps=4))))
    check("ready: step skipping and edits never share", st.ready_key("ecto", NS(**dict(base, cache="fbc"))) is None
          and st.ready_key("ecto", NS(**dict(base, vace_video="x.mp4"))) is None)

    free = {"gb": 14.0}
    fake = NS(device=torch.device, cuda=NS(mem_get_info=lambda d: (free["gb"] * mem.GB, 15 * mem.GB), empty_cache=lambda: None,
                                           is_available=lambda: False, OutOfMemoryError=MemoryError))
    pipe = NS(text_encoder=torch.nn.Linear(4, 4), _ecto_te_device="cpu")
    check("second GPU: the text encoder stays there", mem._text_encoders_on_second_gpu(pipe, fake) == torch.device("cpu"))
    free["gb"] = 0.5
    check("second GPU: placed once, not re-checked", mem._text_encoders_on_second_gpu(pipe, fake) is not None)
    tight = NS(text_encoder=torch.nn.Linear(4, 4), _ecto_te_device="cpu")
    check("second GPU: too little room falls back", mem._text_encoders_on_second_gpu(tight, fake) is None and tight._ecto_te_device is None)

    te = pipe.text_encoder
    st.SERVE_STATE["te_cache"] = {"k": {"text_encoder": te}}
    st.SERVE_STATE["ready"] = ("k1", NS(pipe=pipe))
    st.park_serve_components(fake)
    check("ready: parking leaves its text encoder alone", te._ecto_stays_on is not None)
    check("ready: other settings release it", st.take_ready("k2", fake) is None and te._ecto_stays_on is None
          and "ready" not in st.SERVE_STATE)
    te._ecto_stays_on = torch.device("cpu")
    st.park_serve_components(fake)
    check("ready: a failed job's text encoder is parked again", te._ecto_stays_on is None)
    st.SERVE_STATE.update(active=False, te_cache={})


def test_flash_preset():
    c = mod("cli")
    args = c.build_parser().parse_args(["--model", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "--prompt", "x", "--output", "o.mp4", "--preset", "flash"])
    c.apply_preset(args, ["--preset", "flash"])
    check("flash: two half-size steps of three, trained sampler", (args.coarse_steps, args.steps, args.scheduler) == (2, 3, "flow-dmd"))


def json_regions():
    return [{"frame": 5, "shape": {"type": "polygon", "points": [[0.1, 0.1], [0.4, 0.1], [0.3, 0.5]]},
             "instruction": "a tiger"},
            {"frame": 3, "start": 1, "end": 20, "mode": "text", "instruction": "SALE",
             "shape": {"type": "rect", "x": 0.6, "y": 0.1, "w": 0.3, "h": 0.1}}]


def test_shape_matrix():
    """The 15 requests Studio sends (tests/fixtures/shapes.json) end at the right final frame in the engine."""
    import json
    m = mod("loading")
    spec = {"default_hw": (480, 832), "res_mult": 16, "frame_mult": 4, "fps": 16, "default_frames": 81}
    rows = json.loads((ROOT / "tests" / "fixtures" / "shapes.json").read_text())
    check("shapes: 15 combinations", len(rows) == 15)
    for r in rows:
        q = r["request"]
        args = NS(size=q.get("size", ""), height=q.get("height", 0), width=q.get("width", 0), upscale=q.get("upscale", 1),
                  seconds=2, frames=0, fps=16, frame_trade=False)
        _, h, w, _ = m.resolve_shape(args, spec)
        up = int(args.upscale or 1)
        gh, gw = (m.snap_dim(h // up, 16), m.snap_dim(w // up, 16)) if up > 1 else (h, w)
        name = f"shapes: {r['shape']} {r['size']} -> {w}x{h}"
        ok = h % 16 == 0 and w % 16 == 0 and gh * up == h and gw * up == w
        if r["shape"] == "tall":
            ok = ok and h > w and abs(w / h - 9 / 16) < 0.02
        elif r["shape"] == "square":
            ok = ok and h == w
        else:
            ok = ok and w > h
        if r["size"] == "1080p":
            ok = ok and min(h, w) >= 1080 and up == 2
        check(name, ok)


if __name__ == "__main__":
    for t in (test_runtime_embedded, test_package_layout, test_loading, test_base_and_memory, test_guidance_and_text,
              test_parallel_and_output, test_cli, test_catalog, test_torch_parts, test_long_video, test_region_edit,
              test_studio_ops, test_shape_matrix, test_ready_setup, test_flash_preset):
        t()
    print(f"{len(FAILS)} failed" if FAILS else "all passed")
    sys.exit(1 if FAILS else 0)
