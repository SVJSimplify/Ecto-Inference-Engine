"""Regional compile, step caching, step profiling and first-block cache variants."""

# ruff: noqa: F401, E402

import argparse
import copy
import gc
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

from .base import (  # noqa: F401
    _quiet,
    ecto_home,
    log,
)

# ---------------------------------------------------------------- step caching & Ecto speed innovations


def compile_blocks_regional(torch_mod, denoiser, mode: str) -> int:
    """torch.compile each repeated transformer block's own forward. Returns blocks compiled (0 = none)."""
    blocks = None
    for name in ("blocks", "transformer_blocks", "single_transformer_blocks"):
        cand = getattr(denoiser, name, None)
        if isinstance(cand, torch_mod.nn.ModuleList) and len(cand):
            blocks = cand
            break
    if blocks is None:
        return 0
    try:
        import torch._dynamo as dynamo

        # 30 identical blocks share one graph; leave headroom so none fall back to eager.
        dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, len(blocks) + 8)
        for blk in blocks:
            if hasattr(blk, "_ecto_inner_forward"):
                # Streamed block (low-VRAM prefetch): compile only the math, not the weight loading.
                blk._ecto_inner_forward = torch_mod.compile(blk._ecto_inner_forward, mode=mode, dynamic=False)
            else:
                blk.forward = torch_mod.compile(blk.forward, mode=mode, dynamic=False)
    except Exception as exc:
        log(f"Per-block torch.compile('{mode}') skipped: {exc}")
        return 0
    return len(blocks)


def enable_step_cache(pipe, denoiser, method: str, threshold: float, diffusers_mod, torch_mod, schedule_aware: bool = True, total_steps: int = 30):
    """Attach a Diffusers cache hook to a denoiser. Returns (label, schedule_controller)."""
    if method == "off":
        return None, None
    if denoiser is None or not hasattr(denoiser, "enable_cache"):
        log("Step cache skipped: this diffusers version or model has no cache hooks.")
        return None, None
    try:
        cfg = None
        if method == "fbc":
            cfg = diffusers_mod.FirstBlockCacheConfig(threshold=threshold)
            label = f"first-block-cache(threshold={threshold}{', schedule=cosine' if schedule_aware else ''})"
        elif method == "taylorseer":
            cfg = diffusers_mod.TaylorSeerCacheConfig(taylor_factors_dtype=torch_mod.float32)
            label = "taylorseer"
        elif method == "pab":
            cfg = diffusers_mod.PyramidAttentionBroadcastConfig(
                spatial_attention_block_skip_range=2,
                spatial_attention_timestep_skip_range=(100, 800),
                current_timestep_callback=lambda: pipe.current_timestep,
            )
            label = "pyramid-attention-broadcast"
        else:
            raise ValueError(f"unknown cache method {method}")
        denoiser.enable_cache(cfg)
        sched_ctrl = None
        if method == "fbc" and schedule_aware and hasattr(cfg, "threshold"):
            sched_ctrl = ScheduleAwareCacheWrapper(denoiser, cfg, threshold, total_steps)
            sched_ctrl.install()
        return label, sched_ctrl
    except Exception as exc:
        log(f"Step cache '{method}' not applied: {exc}")
        return None, None


class StepProfiler:
    """--profile: where the GPU time of a denoising step goes.

    Profiles a few steps after warm-up (compile and caches settle in the first steps), then groups
    GPU kernel time into attention / matmul (linear layers) / memory copies (weight streaming) /
    other (norms, modulation, residual adds, RoPE, fused Triton kernels...)."""

    ATTN = ("attention", "fmha", "flash", "sdpa", "qattn", "sage", "attn_fwd", "_attn", "flex")
    # triton_tem = Inductor matmul templates; cutlass/xmma/gemm = cuBLAS/CUTLASS GEMMs (fp16 and int8)
    MATMUL = ("gemm", "_int_mm", "triton_tem", "aten::mm", "aten::addmm", "aten::bmm", "aten::linear", "aten::matmul", "cutlass", "xmma")
    COPY = ("memcpy", "memset", "aten::copy_", "aten::_to_copy")

    def __init__(self, torch_mod, pipe, device: str, start_step: int = 3, active: int = 3):
        self.torch, self.pipe, self.is_cuda = torch_mod, pipe, device == "cuda"
        self.start_step, self.active = start_step, active
        self.step = 0
        self.prof = None
        self.result = None
        self._orig_step = None

    def install(self) -> bool:
        sched = getattr(self.pipe, "scheduler", None)
        if sched is None or not hasattr(sched, "step"):
            return False
        self._orig_step = sched.step
        prof_ctl = self

        def profiled_step(*a, **kw):
            out = prof_ctl._orig_step(*a, **kw)
            prof_ctl.step += 1
            if prof_ctl.step == prof_ctl.start_step:
                prof_ctl._start()
            elif prof_ctl.prof is not None and prof_ctl.step == prof_ctl.start_step + prof_ctl.active:
                prof_ctl._stop()
            return out

        profiled_step._ecto_step_clock = getattr(self._orig_step, "_ecto_step_clock", False)  # clock stays in the chain
        sched.step = profiled_step
        return True

    def _start(self):
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self.is_cuda else [])
        self.prof = profile(activities=acts)
        if self.is_cuda:
            self.torch.cuda.synchronize()
        self.prof.start()

    def _stop(self):
        if self.is_cuda:
            self.torch.cuda.synchronize()
        self.prof.stop()
        n_steps = self.step - self.start_step
        cats = {"attention": 0.0, "matmul": 0.0, "copy": 0.0, "other": 0.0}
        rows = []
        for evt in self.prof.key_averages():
            name = evt.key
            if self.is_cuda:
                # Only the GPU-side events (kernels, memcpy). CPU ops also carry their kernels' time,
                # so counting both would double it.
                if not str(getattr(evt, "device_type", "")).upper().endswith("CUDA"):
                    continue
                t = getattr(evt, "self_device_time_total", None)
                if t is None:
                    t = getattr(evt, "self_cuda_time_total", 0)
            else:
                if not name.startswith("aten::"):
                    continue
                t = evt.self_cpu_time_total
            if not t or t <= 0:
                continue
            low = name.lower()
            cat = ("attention" if any(k in low for k in self.ATTN) else
                   "matmul" if any(k in low for k in self.MATMUL) else
                   "copy" if any(k in low for k in self.COPY) else "other")
            cats[cat] += t
            rows.append((t, cat, name))
        total = sum(cats.values()) or 1.0
        rows.sort(reverse=True)
        self.result = {
            "steps_profiled": n_steps,
            "gpu_ms_per_step" if self.is_cuda else "cpu_ms_per_step": round(total / 1000 / max(1, n_steps), 1),
            **{f"{k}_pct": round(100 * v / total, 1) for k, v in cats.items()},
            "top_kernels": [{"name": n[:90], "cat": c, "ms_per_step": round(t / 1000 / max(1, n_steps), 2)} for t, c, n in rows[:8]],
        }
        self.prof = None
        r = self.result
        log(f"Profile ({n_steps} steps, {'GPU' if self.is_cuda else 'CPU'} time): attention {r['attention_pct']}% | "
            f"matmul {r['matmul_pct']}% | other (norms/elementwise) {r['other_pct']}% | copies {r['copy_pct']}%")
        for row in r["top_kernels"]:
            log(f"  {row['ms_per_step']:>8} ms/step  [{row['cat']}] {row['name']}")

    def finish(self):
        if self.prof is not None:  # run ended inside the window
            self._stop()
        sched = getattr(self.pipe, "scheduler", None)
        if self._orig_step is not None and sched is not None:
            sched.step = self._orig_step
        return self.result


class StepClock:
    """Sync-free denoising step counter.

    Wraps ``scheduler.step`` (called exactly once per denoising step) so wrappers can detect
    step boundaries without reading the timestep tensor back to the host (``.item()`` forces a
    GPU sync on every forward and breaks torch.compile graphs).
    """

    value = 0
    installed = False

    @classmethod
    def install(cls, pipe) -> bool:
        sched = getattr(pipe, "scheduler", None)
        step_fn = getattr(sched, "step", None)
        if step_fn is None:
            cls.installed = False
            return False
        if getattr(step_fn, "_ecto_step_clock", False):
            cls.installed = True
            return True

        def clocked_step(*a, **kw):
            try:
                return step_fn(*a, **kw)
            finally:
                cls.value += 1

        clocked_step._ecto_step_clock = True
        sched.step = clocked_step
        cls.installed = True
        return True


def _timestep_key(t):
    """Step identity for wrapper bookkeeping; uses StepClock when installed (no GPU sync)."""
    if StepClock.installed:
        return StepClock.value
    if t is None:
        return None
    try:
        if hasattr(t, "detach"):
            flat = t.detach().flatten()
            return round(float(flat[0].item()), 6) if flat.numel() > 0 else None
        return round(float(t), 6)
    except Exception:
        return str(t)


def _fbc_head_hooks(denoiser):
    """Diffusers' FirstBlockCache copies `threshold` into its leader hook at enable time,
    so mutating the config afterwards has no effect. Return the live hooks to update instead."""
    hooks = []
    for mod in denoiser.modules():
        registry = getattr(mod, "_diffusers_hook", None)
        get_hook = getattr(registry, "get_hook", None)
        if get_hook is None:
            continue
        hook = get_hook("fbc_leader_block_hook")
        if hook is not None and hasattr(hook, "threshold"):
            hooks.append(hook)
    return hooks


class CalibratedStepCache:
    """Step skipping with a per-model calibration (TeaCache/MagCache idea, measured by Ecto itself).

    Every step runs block 0. Its residual change r (vs the previous step) is cheap to measure, but how
    much the *output* changes for a given r depends on where we are in the schedule. A calibration run
    (computes every step) records, per step position, ratio = output-residual change / r. At run time:
        estimated output drift  = ratio(step) * r
        accumulated drift      += estimated drift
        skip blocks 1..N (reuse the cached residual) while accumulated drift < threshold.
    Early steps (layout forms there), the last step, and runs of more than `max_skips` are never skipped.
    State is per call within a step (call 0 = cond, call 1 = uncond), so each CFG branch keeps its own.
    """

    BINS = 20

    def __init__(self, torch_mod, denoiser, model_key: str, threshold: float, total_steps: int, calibrate: bool,
                 max_skips: int = 3):
        self.torch = torch_mod
        self.denoiser = denoiser
        self.threshold = float(threshold)
        self.total_steps = max(1, int(total_steps))
        self.calibrate = calibrate
        self.max_skips = max_skips
        self.warmup = max(2, int(round(0.1 * self.total_steps)))
        self.path = self.path_for(model_key)
        self.model_key = model_key
        self.curve = None if calibrate else self.load_curve(self.path)
        self.states = {}
        self.samples = []  # (step_frac, r, o) from calibration
        self.skipped = 0
        self.computed = 0
        self._orig = []
        self._step = None
        self._base = None
        self._call = 0
        self.cur = None

    @staticmethod
    def path_for(model_key: str) -> Path:
        return ecto_home() / "cache" / "step_calibration" / (hashlib.sha1(model_key.encode()).hexdigest()[:16] + ".json")

    @staticmethod
    def load_curve(path):
        try:
            data = json.loads(Path(path).read_text())
            ratio = [float(x) for x in data["ratio"]]
            return ratio if len(ratio) == CalibratedStepCache.BINS else None
        except Exception:
            return None

    @property
    def label(self) -> str:
        if self.calibrate:
            return "calibrating(step-skip, computes every step)"
        return f"calibrated-skip(threshold={self.threshold})"

    def _blocks(self):
        blocks = getattr(self.denoiser, "blocks", None) or getattr(self.denoiser, "transformer_blocks", None)
        return list(blocks) if blocks is not None and len(blocks) >= 3 else None

    def install(self) -> bool:
        blocks = self._blocks()
        if blocks is None or (not self.calibrate and self.curve is None):
            return False
        ctrl = self
        outer = self.denoiser.forward

        def tracked_forward(*a, **kw):
            # StepClock counts forever; make the step local to this generation. A new pipe call
            # (e.g. the next --extend chunk) starts again from step 0 with fresh state.
            if ctrl._base is None or StepClock.value - ctrl._base >= ctrl.total_steps:
                ctrl._base, ctrl._step, ctrl.states = StepClock.value, None, {}
            step = StepClock.value - ctrl._base
            if step != ctrl._step:
                ctrl._step, ctrl._call = step, 0
            else:
                ctrl._call += 1
            ctrl.cur = ctrl.states.setdefault(ctrl._call, {"acc": 0.0, "run": 0, "prev_r0": None, "R": None, "prevR": None, "r": None})
            ctrl.cur["step"] = step
            ctrl.cur.pop("h0", None)
            try:
                return outer(*a, **kw)
            finally:
                ctrl.cur = None

        def head(inner):
            def fwd(hidden_states, *a, **kw):
                st = ctrl.cur
                out = inner(hidden_states, *a, **kw)
                if st is None:  # blocks called outside the tracked forward: just compute
                    return out
                res0 = out - hidden_states  # kept in model dtype (half the memory); measured in fp32
                r = None
                if st["prev_r0"] is not None:
                    prev = st["prev_r0"].float()
                    r = float((res0.float() - prev).abs().mean() / (prev.abs().mean() + 1e-8))
                st["prev_r0"], st["h0"], st["r"] = res0, out, r
                st["skip"] = (not ctrl.calibrate) and ctrl._should_skip(st, r)
                return out
            return fwd

        def middle(inner):
            def fwd(hidden_states, *a, **kw):
                st = ctrl.cur
                return hidden_states if (st is not None and st.get("skip")) else inner(hidden_states, *a, **kw)
            return fwd

        def tail(inner):
            def fwd(hidden_states, *a, **kw):
                st = ctrl.cur
                if st is None or "h0" not in st:
                    return inner(hidden_states, *a, **kw)
                if st["skip"]:
                    ctrl.skipped += 1
                    # From block 0's output, not `hidden_states`: models like VACE add control hints
                    # between blocks, and those are already inside the cached residual R.
                    return st["h0"] + st["R"]
                out = inner(hidden_states, *a, **kw)
                R = out - st["h0"]
                if ctrl.calibrate and st["R"] is not None and st["r"]:
                    prev = st["R"].float()
                    o = float((R.float() - prev).abs().mean() / (prev.abs().mean() + 1e-8))
                    ctrl.samples.append((ctrl._frac(st["step"]), st["r"], o))
                st["R"] = R
                st["acc"], st["run"] = 0.0, 0
                ctrl.computed += 1
                return out
            return fwd

        wrapped = [(self.denoiser, outer, tracked_forward), (blocks[0], blocks[0].forward, head(blocks[0].forward))]
        wrapped += [(b, b.forward, middle(b.forward)) for b in blocks[1:-1]]
        wrapped.append((blocks[-1], blocks[-1].forward, tail(blocks[-1].forward)))
        for mod, _orig, new in wrapped:
            mod.forward = new
        self._orig = wrapped
        return True

    def _frac(self, step) -> float:
        return min(1.0, max(0.0, step / max(1, self.total_steps - 1)))

    def _ratio(self, frac: float) -> float:
        i = min(self.BINS - 1, int(frac * self.BINS))
        return self.curve[i]

    def _should_skip(self, st, r) -> bool:
        step = st["step"]
        if r is None or st["R"] is None or step < self.warmup or step >= self.total_steps - 1 or st["run"] >= self.max_skips:
            return False
        est = self._ratio(self._frac(step)) * r
        if st["acc"] + est < self.threshold:
            st["acc"] += est
            st["run"] += 1
            return True
        return False

    def finish(self):
        """Restore the original forwards; after a calibration run, save (merge) the curve."""
        for mod, orig, ours in reversed(self._orig):
            if mod.forward is ours:  # something wrapped on top of us later: leave that chain intact
                mod.forward = orig
        self._orig = []
        self.states = {}  # free cached residuals
        if not self.calibrate or not self.samples or getattr(self, "samples_disabled", False):
            return
        sums, counts = [0.0] * self.BINS, [0] * self.BINS
        for frac, r, o in self.samples:
            if r > 1e-6:
                i = min(self.BINS - 1, int(frac * self.BINS))
                sums[i] += o / r
                counts[i] += 1
        old = {}
        try:
            old = json.loads(self.path.read_text())
        except Exception as _exc:
            _quiet(_exc, "_fbc_head_hooks")
        o_sums = old.get("sums", [0.0] * self.BINS)
        o_counts = old.get("counts", [0] * self.BINS)
        sums = [a + b for a, b in zip(sums, o_sums)]
        counts = [a + b for a, b in zip(counts, o_counts)]
        # Empty bins (e.g. warm-up steps) take the nearest filled neighbour.
        ratio = [s / c if c else None for s, c in zip(sums, counts)]
        filled = [i for i, v in enumerate(ratio) if v is not None]
        if not filled:
            return
        ratio = [ratio[i] if ratio[i] is not None else ratio[min(filled, key=lambda j: abs(j - i))] for i in range(self.BINS)]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"model": self.model_key, "bins": self.BINS, "ratio": [round(x, 5) for x in ratio],
                                         "sums": sums, "counts": counts, "runs": int(old.get("runs", 0)) + 1}))
        log(f"Step-skip calibration saved ({len(self.samples)} samples, {int(old.get('runs', 0)) + 1} run(s)): {self.path}")

    def stats(self):
        return {"skipped_block_passes": self.skipped, "computed_block_passes": self.computed,
                "calibrating": self.calibrate, "threshold": None if self.calibrate else self.threshold}


class ExtrapolatedFBC:
    """First-Block Cache that *predicts* skipped steps instead of repeating the last one.

    Stock FBC reuses the last computed tail residual (blocks 2..N) unchanged on a skipped step.
    The residual drifts smoothly across denoising steps, so we extrapolate it linearly from the
    last two computed steps: r_k = r1 + beta * (k - k1) / (k1 - k0) * (r1 - r0). beta=0 is stock FBC.
    State is per cache context (cond / uncond), so each CFG branch keeps its own history.
    """

    def __init__(self, torch_mod, denoiser, beta: float):
        self.torch = torch_mod
        self.denoiser = denoiser
        self.beta = float(beta)
        self.predicted = 0

    def _hooks(self):
        head = tail = None
        for mod in self.denoiser.modules():
            get_hook = getattr(getattr(mod, "_diffusers_hook", None), "get_hook", None)
            if get_hook is None:
                continue
            h = get_hook("fbc_leader_block_hook")
            if h is not None:
                head = h
            b = get_hook("fbc_block_hook")
            if b is not None and getattr(b, "is_tail", False):
                tail = b
        return head, tail

    def install(self) -> bool:
        head, tail = self._hooks()
        if head is None or tail is None or self.beta <= 0:
            return False
        ctrl = self
        head_fwd, tail_fwd = head.fn_ref.forward, tail.fn_ref.forward

        def head_forward(*a, **kw):
            st = head.state_manager.get_state()
            if st.tail_block_residuals is None:  # fresh run / reset: forget history
                st._ecto_hist, st._ecto_k = [], -1
            st._ecto_k = getattr(st, "_ecto_k", -1) + 1
            hist = getattr(st, "_ecto_hist", [])
            if len(hist) == 2 and st.tail_block_residuals is not None and st.tail_block_residuals[0] is not None:
                (k0, r0), (k1, r1) = hist
                d = min(2.0, (st._ecto_k - k1) / max(1, k1 - k0))
                pred = r1 + (r1 - r0) * (ctrl.beta * d)
                st.tail_block_residuals = (pred, *st.tail_block_residuals[1:])
            out = head_fwd(*a, **kw)
            if not st.should_compute and len(hist) == 2:
                ctrl.predicted += 1
            return out

        def tail_forward(*a, **kw):
            out = tail_fwd(*a, **kw)
            st = tail.state_manager.get_state()
            if st.should_compute and st.tail_block_residuals is not None and st.tail_block_residuals[0] is not None:
                hist = getattr(st, "_ecto_hist", [])
                hist.append((getattr(st, "_ecto_k", 0), st.tail_block_residuals[0]))
                st._ecto_hist = hist[-2:]
            return out

        head.fn_ref.forward = head_forward
        tail.fn_ref.forward = tail_forward
        return True


class ScheduleAwareCacheWrapper:
    """Adjusts FirstBlockCache threshold along a cosine progress curve (strict early, relaxed late)."""

    def __init__(self, denoiser, cache_cfg, base_threshold: float, total_steps: int):
        self.denoiser = denoiser
        self.cache_cfg = cache_cfg
        self.base_threshold = float(base_threshold)
        self.total_steps = max(1, int(total_steps))
        self.orig = denoiser.forward
        self.step_idx = 0
        self.last_t_key = None
        self.updates = 0
        self.min_thresh = self.base_threshold
        self.max_thresh = self.base_threshold
        self.live_hooks = []

    def install(self):
        self.live_hooks = _fbc_head_hooks(self.denoiser)
        if not self.live_hooks:
            log("Schedule-aware cache: no live FirstBlockCache hook found; using a fixed threshold.")
        self.denoiser.forward = self

    def __call__(self, *args, **kwargs):
        t = kwargs.get("timestep") if "timestep" in kwargs else (args[1] if len(args) > 1 else None)
        key = _timestep_key(t)
        if key != self.last_t_key:
            self.step_idx += 1
            self.last_t_key = key
            progress = min(1.0, max(0.0, (self.step_idx - 1) / max(1, self.total_steps - 1)))
            if progress < 0.25:
                scale = 0.40
            elif progress >= 0.70:
                scale = 1.35
            else:
                # Smooth cosine ramp from 0.75 to 1.15 in middle trajectory
                mid_p = (progress - 0.25) / 0.45
                scale = 0.75 + 0.40 * (0.5 * (1.0 - math.cos(math.pi * mid_p)))
            cur_thresh = min(0.25, max(0.005, round(self.base_threshold * scale, 5)))
            try:
                self.cache_cfg.threshold = cur_thresh
                for hook in self.live_hooks:
                    hook.threshold = cur_thresh
                if self.live_hooks:
                    self.updates += 1
                self.min_thresh = min(self.min_thresh, cur_thresh)
                self.max_thresh = max(self.max_thresh, cur_thresh)
            except Exception as _exc:
                _quiet(_exc, "_fbc_head_hooks")
        return self.orig(*args, **kwargs)

    def stats(self):
        return {
            "base_threshold": self.base_threshold,
            "min_threshold": round(self.min_thresh, 5),
            "max_threshold": round(self.max_thresh, 5),
            "updates": self.updates,
        }
