"""One generation pass: load, apply speedups, run and write the clip."""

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

from .attention import (  # noqa: F401
    HeadPruner,
    SparseAttention,
    ecto_attention_patch,
    install_block_layer_hooks,
)
from .base import (  # noqa: F401
    DENOISER_ATTRS,
    GB,
    TEXT_ENCODER_ATTRS,
    VIDEO_EXTS,
    _quiet,
    log,
    module_gb,
    pick_dtype,
)
from .doctor import (  # noqa: F401
    fast_attention_context,
)
from .guidance import (  # noqa: F401
    AsymmetricCfgWrapper,
    LateCfgCacheWrapper,
    MotionGatedFFNController,
    MotionStepTracker,
    MotionThrottleController,
    NAGController,
    StaticCrossAttnKVCache,
    StaticRoPECache,
)
from .loading import (  # noqa: F401
    detect_family,
    is_video_pipeline,
    load_pipeline,
    resolve_shape,
    snap_dim,
    snap_frames,
)
from .local_models import (  # noqa: F401
    _available_system_ram_gb,
    _model_disk_gb,
)
from .lora import (  # noqa: F401
    apply_lora_and_scheduler,
    lora_specs,
)
from .memory import (  # noqa: F401
    _mem_debug_str,
    _move_attrs,
    decode_park_always,
    is_oom,
    _ram_available_gb,
    apply_memory_plan,
    choose_memory_plan,
    component_sizes,
)
from .profile import CfgCutWrapper, log_profile, model_profile  # noqa: F401
from .long_video import ChunkJoiner, chunk_kept_estimate, extra_chunks_for, parse_chunk_prompts  # noqa: F401
from .region_edit import parse_regions, run_region_edit  # noqa: F401
from .output import (  # noqa: F401
    StageTimer,
    _result_frames,
    add_audio_mmaudio,
    compute_motion_score,
    finish_frames,
    fit_image,
    frames_to_uint8_list,
    interpolate_frames,
    load_rgb_image,
    quality_fixes,
    quality_report,
    save_clip_latents,
    set_conditioning,
    to_conditioning_pipeline,
    upscale_frames,
    mux_audio,
    write_video,
)
from .parallel import (  # noqa: F401
    PipelineModelParallel,
    SequenceSplitFFNController,
    WanSequenceParallel,
    can_fit_sharded_resident,
    initialize_cuda_devices,
    install_split_vae_decode,
    parse_parallel_devices,
    prepare_dual_device,
)
from .quant import (  # noqa: F401
    maybe_quantize_module,
    quantize_denoiser_w8a8,
)
from .refine import (  # noqa: F401
    BaseWeights,
    DEFAULT_JUDGE,
    Judge,
    _start_schedule_at,
    pick_best_draft,
    read_video_rgb,
    run_coarse_to_fine,
    run_draft_and_refine,
    run_from_init_video,
    unwanted_concepts,
)
from .state import (  # noqa: F401
    DEBUG_STATE,
    SERVE_STATE,
    _JobCancelled,
    _serve_te_key,
    debug_stage,
    ready_key,
    release_ready,
    take_ready,
    park_text_encoders,
    serve_cancel_requested,
    serve_event,
)
from .step_cache import (  # noqa: F401
    CalibratedStepCache,
    ExtrapolatedFBC,
    StepClock,
    StepProfiler,
    compile_blocks_regional,
    enable_step_cache,
)
from .text_encoders import (  # noqa: F401
    PromptEmbeddingCache,
    _detect_skippable_text_encoders,
    apply_fp16_storage,
    build_int8_text_encoder,
)
from .vae import (  # noqa: F401
    install_fp16_vae,
    install_light_vae,
    install_tiny_vae,
)

# ---------------------------------------------------------------- one generation pass


def parse_vace_box(box) -> tuple:
    """"x,y,w,h" as fractions of the frame -> clamped (x, y, w, h). Clear errors for a box that can't work."""
    try:
        bx, by, bw, bh = (float(v) for v in str(box).split(","))
    except ValueError:
        raise ValueError("The edit area must be 4 numbers: x,y,width,height (fractions of the frame, e.g. 0.25,0.25,0.5,0.5).") from None
    x0, y0 = max(0.0, bx), max(0.0, by)
    x1, y1 = min(1.0, bx + bw), min(1.0, by + bh)
    if x1 - x0 < 0.03 or y1 - y0 < 0.03:
        raise ValueError("The edit area is too small or outside the frame. Draw a bigger box around what to change.")
    return x0, y0, x1 - x0, y1 - y0


def validate_edit_args(args):
    """Fail in a second, before a model loads, when an edit can't work."""
    if getattr(args, "vace_video", ""):
        parse_vace_box(getattr(args, "vace_box", "") or "0,0,1,1")


def prepare_pass(mode: str, args, hw, torch_mod, diffusers_mod, keep_ready: bool = False):
    """Load the model and install every speedup. Returns what generation needs; `keep_ready` = later jobs may reuse it."""
    device = hw["device"]
    precision = args.precision if mode == "ecto" or args.baseline_precision == "same" else args.baseline_precision
    dtype, dtype_reason = pick_dtype(torch_mod, hw, precision)

    t_load0 = time.perf_counter()
    load_parts, load_mark_t = {}, [t_load0]

    def load_mark(name):
        # Where the load time goes, written to metrics as load_breakdown (Phase 1: measure before fixing).
        now = time.perf_counter()
        load_parts[name] = round(load_parts.get(name, 0.0) + now - load_mark_t[0], 2)
        load_mark_t[0] = now
    fast_shards_enabled = getattr(args, "fast_shards", "auto") != "off"
    te_choice = getattr(args, "text_encoder", "auto") if mode == "ecto" else "fp16"
    if te_choice == "auto":
        # Low-VRAM / low-RAM tiers: int8 halves the 12.5 GB UMT5 so it fits beside the model (no swapping).
        ram = _available_system_ram_gb()
        disk_gb = _model_disk_gb(args.model)
        # RAM: big models (Wan2.2 5B: ~32 GB on disk) got the Kaggle VM killed while loading with the
        # full text encoder; int8 saves ~4-6 GB of RAM.
        ram_tight = 0 < ram < 16 or (disk_gb > 0 and 0 < ram < disk_gb + 4)
        te_choice = "int8" if hw["device"] == "cuda" and (hw["total_vram_gb"] < 12.5 or ram_tight) else "fp16"
        log(f"[debug] text encoder auto -> {te_choice} (vram {hw['total_vram_gb']} GB, ram_avail {ram:.1f} GB, model on disk {disk_gb:.1f} GB)")
    args._te_variant = "int8" if te_choice == "int8" else "fp"
    # A set-up that later prompts reuse needs its text encoder even when this prompt is cached.
    skip_te = _detect_skippable_text_encoders(diffusers_mod, torch_mod, args, dtype) if mode == "ecto" and not keep_ready else None
    te_int8_label = None
    if not skip_te and te_choice == "int8":
        try:
            k8 = ("int8", str(args.model))
            te8 = SERVE_STATE["te_cache"].get(k8, {}).get("text_encoder") if SERVE_STATE["active"] else None
            if te8 is None:
                te8 = build_int8_text_encoder(args, torch_mod)
                if SERVE_STATE["active"]:
                    SERVE_STATE["te_cache"][k8] = {"text_encoder": te8}
            if hw["device"] != "cuda" or hw.get("cc", (8, 0))[0] < 6:
                te8 = te8.float()  # CPU / Maxwell: compute in fp32 (int8 weights stay int8)
            skip_te = {"text_encoder": te8}
            te_int8_label = "int8"
        except Exception as exc:
            log(f"int8 text encoder unavailable ({str(exc).splitlines()[0][:160]}); using the normal one.")
            args._te_variant = "fp"
    load_mark("text_encoder_prep")
    if skip_te:
        log("Prompt cache hit detected; skipping text encoder weights during load.")
    log(f"Stage 1/3: Loading pipeline ({_mem_debug_str(torch_mod)})")
    serve_event("stage", stage="loading")
    te_key = _serve_te_key(args, dtype)
    reuse_te = SERVE_STATE["te_cache"].get(te_key) if (SERVE_STATE["active"] and not skip_te) else None
    if reuse_te:
        log(f"Serve mode: reusing loaded {', '.join(reuse_te)} (skips the text-encoder load).")
    # Serve mode keeps a clean copy of the loaded pipeline in RAM: the next job with the same model starts from a
    # copy (about a second) instead of reading the weights from disk again (30+ s on Kaggle).
    pipe_key = None
    if SERVE_STATE["active"] and mode == "ecto" and not int(getattr(args, "refine_steps", 0) or 0):
        te_ids = sorted(f"{k}:{id(v)}" for k, v in ((reuse_te or skip_te) or {}).items()) if isinstance(reuse_te or skip_te, dict) else str(bool(skip_te))
        pipe_key = json.dumps([str(args.model), str(dtype), te_ids, bool(getattr(args, "local_files_only", False))])
    cached = SERVE_STATE.setdefault("pipe_cache", {}).get(pipe_key) if pipe_key else None
    if cached is None and SERVE_STATE.get("pipe_cache"):
        # A different model: drop the spare copy of the old one before loading, or both (plus a new spare copy)
        # sit in RAM at once and Kaggle kills the notebook for running out of memory.
        SERVE_STATE["pipe_cache"] = {}
        import gc
        gc.collect()
        log("Serve mode: switching models, freed the previous one from RAM.")
    if cached is not None:
        memo = {}
        for attr in TEXT_ENCODER_ATTRS:  # shared, never copied (they are big and never modified)
            m = getattr(cached, attr, None)
            if m is not None:
                memo[id(m)] = m
        pipe = copy.deepcopy(cached, memo)
        log("Serve mode: model already in memory (skipped loading from disk).")
    else:
        pipe = load_pipeline(
            diffusers_mod,
            args.model,
            dtype,
            skip_attrs=reuse_te or skip_te,
            local_files_only=getattr(args, "local_files_only", False),
            fast_shards=(mode == "ecto" and fast_shards_enabled),
        )
        free_gb = _ram_available_gb()
        if pipe_key and free_gb is not None and free_gb < 12:
            log(f"Serve mode: only {free_gb:.0f} GB of RAM free, not keeping a spare copy of the model.")
            pipe_key = None
        if pipe_key:
            try:
                memo = {}
                for attr in TEXT_ENCODER_ATTRS:
                    m = getattr(pipe, attr, None)
                    if m is not None:
                        memo[id(m)] = m
                SERVE_STATE["pipe_cache"] = {pipe_key: copy.deepcopy(pipe, memo)}  # one model kept at a time
            except Exception as exc:
                log(f"Serve mode: could not keep the model in memory ({str(exc).splitlines()[0][:100]}).")
    if SERVE_STATE["active"] and not skip_te and te_key not in SERVE_STATE["te_cache"]:
        comps = {a: getattr(pipe, a) for a in TEXT_ENCODER_ATTRS if getattr(pipe, a, None) is not None}
        if comps:
            SERVE_STATE["te_cache"] = {te_key: comps}  # one text encoder kept at a time (they are 5-11 GB each)
    load_mark("serve_copy" if cached is not None else "read_weights")
    log(f"Stage 2/3: Pipeline loaded in {time.perf_counter() - t_load0:.1f}s ({_mem_debug_str(torch_mod)})")
    if getattr(args, "image", "") or int(getattr(args, "extend", 0) or 0) > 0 or float(getattr(args, "long", 0) or 0) > 0 \
            or getattr(args, "continue_video", "") or getattr(args, "region_video", "") or getattr(args, "vace_video", ""):
        pipe = to_conditioning_pipeline(pipe, diffusers_mod,
                                        vace_only=bool(getattr(args, "continue_video", "") or getattr(args, "vace_video", "")
                                                      or getattr(args, "region_video", "")))
    family, spec = detect_family(pipe)
    is_video = is_video_pipeline(pipe)
    model_prof = model_profile(pipe)
    log_profile(model_prof)
    want_video = Path(args.output).suffix.lower() in VIDEO_EXTS

    if want_video and not is_video:
        raise SystemExit(
            f"[ecto video] '{args.model}' loads as {type(pipe).__name__}, an image-only pipeline, so it cannot "
            f"produce video. Use a video model, e.g. Wan-AI/Wan2.1-T2V-1.3B-Diffusers or Lightricks/LTX-Video, "
            f"or write to a .png to make a still image."
        )

    if spec and spec["vae_fp32"] and getattr(pipe, "vae", None) is not None:
        pipe.vae.to(dtype=torch_mod.float32)  # Wan VAE is unstable in half precision
    elif hw["pascal_safe"] and device == "cuda" and family is None and getattr(pipe, "vae", None) is not None:
        pipe.vae.to(dtype=torch_mod.float32)

    lora_label = None
    sched_label = None
    vae_label = None
    tr_denoiser = None
    base_weights = None
    if mode == "ecto":
        if int(getattr(args, "refine_steps", 0) or 0) > 0:
            if getattr(args, "quantize", "off") == "w8a8":
                log("--refine-steps is not combined with --quantize w8a8 (the base weights can't be restored); refine off.")
                args.refine_steps = 0
            else:
                changes_weights = bool(lora_specs(args)) or bool(getattr(args, "transformer_weights", ""))
                base_weights = BaseWeights(pipe, weights=changes_weights)
                if changes_weights:
                    log("Draft-and-refine: kept a copy of the original weights for the refine steps.")
        lora_label, sched_label = apply_lora_and_scheduler(pipe, diffusers_mod, args)
        vae_label = (install_tiny_vae(pipe, args, family, torch_mod)
                     or install_light_vae(pipe, args, family, hw, torch_mod)
                     or install_fp16_vae(pipe, args, hw, torch_mod))

    storage_label = None
    if mode == "ecto":
        storage_label = apply_fp16_storage(pipe, args, hw, dtype, torch_mod)

    quant_label = None
    denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
    if mode == "ecto" and args.quantize != "off":
        if args.quantize == "int8-te":
            te_labels = []
            for te_attr in TEXT_ENCODER_ATTRS:
                te_mod = getattr(pipe, te_attr, None)
                if te_mod is not None:
                    q_res = maybe_quantize_module(te_mod, "int8", te_attr)
                    if q_res:
                        te_labels.append(f"{te_attr}:int8")
            quant_label = ",".join(te_labels) if te_labels else None
        elif args.quantize == "w8a8":
            quant_label = quantize_denoiser_w8a8(denoiser, torch_mod, hw)
        else:
            quant_label = maybe_quantize_module(denoiser, args.quantize, "denoiser")

    load_mark("patch_model")
    sizes = component_sizes(pipe)
    frames, height, width, shape_note = resolve_shape(args, spec)
    if getattr(args, "continue_video", "") and spec:
        # About a quarter of the chunk repeats the end of the old clip: generate that much more so the clip
        # really gets the length asked for.
        frames = snap_frames(frames + (frames - 1) // 3, spec["frame_mult"])
    up_factor = int(getattr(args, "upscale", 1) or 1) if mode == "ecto" else 1
    out_h, out_w = height, width
    if up_factor > 1:
        mult = spec["res_mult"] if spec else 16
        height, width = snap_dim(height // up_factor, mult), snap_dim(width // up_factor, mult)
        log(f"Generating at {width}x{height}, upscaling x{up_factor} to {out_w}x{out_h} ({args.upscaler}).")
    raw_parallel_mode = getattr(args, "parallel_mode", "auto") if mode == "ecto" else "single"
    parallel_mode = "cfg" if raw_parallel_mode == "data" else raw_parallel_mode
    max_mode = mode == "ecto" and (args.mode == "max" or parallel_mode in ("pipeline", "model", "async", "data", "cfg", "hybrid"))
    if parallel_mode == "single":
        devices = []
        max_mode = False
    else:
        devices = parse_parallel_devices(args, hw) if mode == "ecto" else []

    init_multi_pref = getattr(args, "init_multi_cuda", "auto")
    need_multi_cuda = (
        init_multi_pref == "on"
        or (init_multi_pref == "auto" and (parallel_mode in ("pipeline", "model", "async") or max_mode or len(devices) >= 2))
    )
    initialized_cuda = []
    if mode == "ecto" and device == "cuda" and need_multi_cuda and init_multi_pref != "off":
        target_devs = devices or ([f"cuda:{i}" for i in range(hw.get("gpu_count", 1))] if hw.get("gpu_count", 1) >= 2 else ["cuda:0"])
        initialized_cuda = initialize_cuda_devices(torch_mod, target_devs)

    def tight_single_gpu(sz, hw_):
        # Denoiser + VAE resident on one GPU with under ~4 GB left for activations OOMs at 720p
        # (Wan 2.2 5B on a 15 GB T4): split the blocks across both GPUs instead.
        dv = sum(sz.get(k, 0.0) for k in (*DENOISER_ATTRS, "vae"))
        return dv > 0 and hw_["free_vram_gb"] - dv < 4.0

    sharded_resident = False
    if mode == "baseline":
        plan = choose_memory_plan("auto", hw, sizes, args.reserve_gb)
        reserve = args.reserve_gb
    else:
        reserve = min(args.reserve_gb, 2.0) if max_mode else args.reserve_gb
        plan = choose_memory_plan(args.offload, hw, sizes, reserve)
        if (
            max_mode
            and len(devices) >= 2
            and denoiser is not None
            and args.offload == "auto"
            and parallel_mode in ("auto", "model", "pipeline", "hybrid", "async")
            and (plan in ("prefetch", "model", "group") or (plan in ("none", "resident") and tight_single_gpu(sizes, hw)))
            and can_fit_sharded_resident(sizes, denoiser, devices, torch_mod, hw, reserve)
        ):
            plan = "resident"
            sharded_resident = True

    model_parallel = None
    if (
        mode == "ecto"
        and max_mode
        and len(devices) >= 2
        and denoiser is not None
        and plan in ("none", "resident")
        and (sharded_resident or parallel_mode in ("model", "pipeline", "async"))
    ):
        cand_mp = PipelineModelParallel(torch_mod, denoiser, devices[0], devices[1])
        if cand_mp.shard_stage1():
            model_parallel = cand_mp

    log(f"[debug] memory plan choice: {plan} (sizes GB {sizes}, free {hw['free_vram_gb']} GB, reserve {reserve} GB)")
    DEBUG_STATE["stage"] = f"placing model ({plan})"
    plan = apply_memory_plan(pipe, plan, torch_mod, device, reserve_gb=reserve)
    DEBUG_STATE["plan"], DEBUG_STATE["sizes"] = plan, sizes
    debug_stage(f"model placed ({plan})")
    if keep_ready and plan == "resident" and device == "cuda" and max_mode and len(devices) >= 2:
        pipe._ecto_te_device = devices[1]
    if mode == "ecto" and fast_shards_enabled and device == "cuda" and plan in ("resident", "prefetch"):
        # Pin compact CPU-resident text encoder tensors (<=4GB with ample RAM headroom) for clean DMA offload.
        avail_ram_gb = _available_system_ram_gb()
        for te_attr in TEXT_ENCODER_ATTRS:
            te_mod = getattr(pipe, te_attr, None)
            if te_mod is None:
                continue
            te_gb = module_gb(te_mod)
            if te_gb > 4.0 or (avail_ram_gb > 0 and avail_ram_gb < te_gb * 2.5):
                continue
            for p in te_mod.parameters():
                if p.device.type == "cpu" and not p.is_pinned():
                    try:
                        p.data = p.data.pin_memory()
                    except Exception:
                        break

    load_mark("place_on_gpu")
    cache_label = None
    step_cal_ctrls = []
    sched_cache_ctrl = None
    cfg_wrapper = None
    cfg_cut_wrapper = None
    expert2_label = None
    asym_wrapper = None
    motion_ctrl = None
    nag_ctrl = None
    seq_split_ctrl = None
    prompt_cache_ctrl = None
    kv_cache_ctrl = None
    rope_cache_ctrl = None
    dual = None
    split_vae_handle = None
    extrap_ctrls = []
    compile_label = None
    run_steps = args.steps
    throttle = MotionThrottleController(enabled=(mode == "ecto" and args.auto_throttle))

    if mode == "ecto":
        if device == "cuda":
            torch_mod.backends.cuda.matmul.allow_tf32 = True
            torch_mod.backends.cudnn.allow_tf32 = True
            # cudnn.benchmark is OFF by default: on Kaggle 2xT4 it caused "illegal memory access"
            # crashes in max mode and huge conv workspaces (14 GB peak, 66 s VAE decode).
            # ECTO_CUDNN_BENCHMARK=1 opts back in.
            torch_mod.backends.cudnn.benchmark = os.environ.get("ECTO_CUDNN_BENCHMARK") == "1"
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            if hasattr(vae, "enable_slicing"):
                vae.enable_slicing()
            denoiser_vae_gb = sum(sizes.get(k, 0.0) for k in (*DENOISER_ATTRS, "vae"))
            tight_vram = device == "cuda" and (hw["free_vram_gb"] - denoiser_vae_gb) < max(4.0, reserve + 1.0)
            long_clip = frames * width * height >= 49 * 480 * 832  # 3+ s at 480p: tiles keep decode memory flat
            if (plan in ("prefetch", "group", "sequential") or width * height >= 720 * 1280 or tight_vram or long_clip) and hasattr(vae, "enable_tiling"):
                vae.enable_tiling()
        if args.fast_steps and args.steps > 10:
            run_steps = max(8, round(args.steps * 0.80))

        if getattr(args, "prompt_cache", "auto") != "off":
            prompt_cache_ctrl = PromptEmbeddingCache(pipe, torch_mod, args.model, dtype, device, args)
            if not prompt_cache_ctrl.install():
                prompt_cache_ctrl = None

        # Clone clean transformer replica for 2-GPU CFG BEFORE attaching step-cache/K-V hooks so each GPU gets independent cache state.
        tr_denoiser = getattr(pipe, "transformer", None)
        if model_parallel is None and max_mode and parallel_mode in ("auto", "cfg", "hybrid"):
            dual = prepare_dual_device(pipe, plan, args, hw, torch_mod)
        if (
            model_parallel is None
            and max_mode
            and len(devices) >= 2
            and denoiser is not None
            and plan in ("none", "resident")
            and dual is None
            and parallel_mode in ("auto", "sequence", "hybrid")
        ):
            # Step caches wrap the first block's output, which is a split object here: few-step runs only.
            if os.environ.get("ECTO_SEQ_PARALLEL", "attention") != "ffn" and getattr(args, "cache", "off") == "off":
                cand_sp = WanSequenceParallel(torch_mod, denoiser, devices[1])
                if cand_sp.install():
                    seq_split_ctrl = cand_sp
                    log(f"Max mode: two-GPU attention on {devices[1]} (each GPU takes half of the video tokens).")
            if seq_split_ctrl is None:
                seq_split_ctrl = SequenceSplitFFNController(torch_mod, denoiser, devices[1])
                if not seq_split_ctrl.install():
                    seq_split_ctrl = None
        if (
            model_parallel is None
            and max_mode
            and len(devices) >= 2
            and denoiser is not None
            and plan in ("none", "resident")
            and dual is None
            and seq_split_ctrl is None
        ):
            cand_mp = PipelineModelParallel(torch_mod, denoiser, devices[0], devices[1])
            if cand_mp.shard_stage1():
                model_parallel = cand_mp
        if model_parallel is not None:
            if not model_parallel.install_wrappers():
                model_parallel = None

        load_mark("two_gpu_setup")
        if denoiser is not None and getattr(args, "kv_cache", "auto") != "off":
            cand_kv = StaticCrossAttnKVCache(denoiser)
            if cand_kv.install():
                kv_cache_ctrl = cand_kv
        if denoiser is not None and getattr(args, "rope_cache", "auto") != "off":
            cand_rope = StaticRoPECache(denoiser)
            if cand_rope.install():
                rope_cache_ctrl = cand_rope

        # With a step cache, compile each transformer block (before the cache hooks wrap them) instead
        # of the whole forward: whole-forward compile traced FBC's Python skip logic and stopped it
        # skipping after ~5 steps on Kaggle (382 s vs 294 s uncompiled).
        regional_compiled = 0
        regional_mode = args.compile
        if regional_mode == "auto":
            # Measured on T4: per-block compile + FBC 278 s vs 294 s uncompiled. Needs Triton (sm_70+).
            try:
                import triton  # noqa: F401

                has_triton = True
            except Exception:
                has_triton = False
            # With 2-GPU guidance the GPU-2 replica is compiled too (below), so the pair stays balanced.
            regional_mode = "default" if (device == "cuda" and hw["cc"] and hw["cc"][0] >= 7 and has_triton) else "off"
        if regional_mode != "off" and plan in ("model", "group", "sequential"):
            # Diffusers/accelerate offload hooks move weights inside the module call; compiled blocks
            # can't follow that. (Ecto's own prefetch streamer is fine: only the block math is compiled.)
            log(f"torch.compile skipped: the '{plan}' memory plan streams weights between CPU and GPU.")
            regional_mode = "off"
        if denoiser is not None and regional_mode != "off" and args.cache != "off" and not isinstance(seq_split_ctrl, WanSequenceParallel):
            regional_compiled = compile_blocks_regional(torch_mod, denoiser, regional_mode)
        expert2 = getattr(pipe, "transformer_2", None)  # Wan 2.2 A14B: the low-noise expert runs the later steps
        expert2_label = None
        if expert2 is not None and args.cache != "off":
            n2 = compile_blocks_regional(torch_mod, expert2, regional_mode) if regional_mode != "off" else 0
            if n2 and regional_compiled:
                import torch._dynamo as _dyn  # both experts' blocks share code objects: room for both sets of graphs

                _dyn.config.cache_size_limit = max(_dyn.config.cache_size_limit, regional_compiled + n2 + 8)
            lbl2, _ = enable_step_cache(pipe, expert2, "fbc" if args.cache in ("calibrated", "calibrate") else args.cache,
                                        args.cache_threshold, diffusers_mod, torch_mod,
                                        schedule_aware=getattr(args, "schedule_cache", "auto") != "off", total_steps=args.steps)
            expert2_label = f"compile({n2})+{lbl2}" if lbl2 else (f"compile({n2})" if n2 else None)
            if expert2_label:
                log(f"Second expert (transformer_2): {expert2_label}.")

        schedule_aware_enabled = getattr(args, "schedule_cache", "auto") != "off"
        if args.cache in ("calibrated", "calibrate"):
            cal_key = f"{args.model}|{type(tr_denoiser).__name__}"
            want_cal = args.cache == "calibrate" or CalibratedStepCache.load_curve(CalibratedStepCache.path_for(cal_key)) is None
            if want_cal and args.cache == "calibrated":
                log("No step-skip calibration for this model yet: this run computes every step and records one "
                    "(slower once; later runs use it). Re-run with --cache calibrate on more prompts to refine it.")
            cal = CalibratedStepCache(torch_mod, tr_denoiser, cal_key, args.cache_threshold, run_steps, want_cal)
            # Needs a step counter (scheduler.step); without one every call would look like a new branch.
            ok = StepClock.install(pipe) and tr_denoiser is not None and cal.install()
            cache_label, sched_cache_ctrl = (cal.label, None) if ok else (None, None)
            if not ok:
                log("Calibrated step skipping unavailable for this model; running without step skipping.")
            if cache_label:
                step_cal_ctrls.append(cal)
        else:
            cache_label, sched_cache_ctrl = enable_step_cache(
                pipe,
                tr_denoiser,
                args.cache,
                args.cache_threshold,
                diffusers_mod,
                torch_mod,
                schedule_aware=schedule_aware_enabled,
                total_steps=run_steps,
            )
        if args.cache == "fbc" and getattr(args, "cache_extrapolate", 0.0) > 0 and tr_denoiser is not None:
            xc = ExtrapolatedFBC(torch_mod, tr_denoiser, args.cache_extrapolate)
            if xc.install():
                extrap_ctrls.append(xc)
                cache_label = f"{cache_label}+extrapolate({args.cache_extrapolate})"
                log("BETA: --cache-extrapolate is experimental; on a T4 it was not faster and drifted further from the original.")

        if mode == "ecto" and denoiser is not None and getattr(args, "nag", "off") == "on":
            if float(args.guidance_scale or 0) > 1.0:
                log("NAG skipped: it is for guidance-1 (few-step) runs; this run uses CFG.")
            else:
                nag_ctrl = NAGController(pipe, denoiser, torch_mod, args)
                if nag_ctrl.install():
                    log(f"NAG on: {len(nag_ctrl.procs)} cross-attention layers, scale {args.nag_scale}, "
                        f"tau {args.nag_tau}, alpha {args.nag_alpha}")
                else:
                    nag_ctrl = None

        # Install motion-gated FFN skipping before compiling/wrapping outer forward loops.
        if denoiser is not None and args.motion_merge != "off":
            motion_ctrl = MotionGatedFFNController(torch_mod, denoiser, args.motion_merge, throttle)
            if not motion_ctrl.install():
                motion_ctrl = None

        # Compile pure denoiser math BEFORE DualDeviceCFG / LateCfgCacheWrapper / AsymmetricCfgWrapper
        # so Python step-cache wrappers stay outside CUDA Graph / Dynamo graphs (no graph breaks).
        compile_target = args.compile
        if compile_target == "auto":
            compile_target = (
                "reduce-overhead"
                if (device == "cuda" and hw["cc"][0] >= 8 and plan in ("none", "resident") and motion_ctrl is None and seq_split_ctrl is None and model_parallel is None)
                else "off"
            )
        if regional_compiled:
            compile_label = f"{regional_mode}/per-block({regional_compiled})"
        elif denoiser is not None and compile_target != "off":
            try:
                denoiser.forward = torch_mod.compile(denoiser.forward, mode=compile_target)
                compile_label = compile_target
            except Exception as exc:
                log(f"torch.compile('{compile_target}') skipped: {exc}")

        if motion_ctrl is not None and denoiser is not None:
            MotionStepTracker(denoiser, motion_ctrl).install()

        if dual is not None:
            if getattr(args, "kv_cache", "auto") != "off":
                StaticCrossAttnKVCache(dual.replica).install()
            if getattr(args, "rope_cache", "auto") != "off":
                StaticRoPECache(dual.replica).install()
            if regional_compiled:
                # Same per-block compile on the GPU-2 replica (before its cache hooks wrap the blocks).
                rep_compiled = compile_blocks_regional(torch_mod, dual.replica, regional_mode)
                if rep_compiled:
                    compile_label = f"{compile_label}+gpu2({rep_compiled})"
            if cache_label and step_cal_ctrls:
                cal_r = CalibratedStepCache(torch_mod, dual.replica, step_cal_ctrls[0].model_key, args.cache_threshold,
                                            run_steps, step_cal_ctrls[0].calibrate)
                if cal_r.install():
                    cal_r.samples_disabled = True
                    step_cal_ctrls.append(cal_r)
            elif cache_label:
                enable_step_cache(
                    pipe,
                    dual.replica,
                    args.cache,
                    args.cache_threshold,
                    diffusers_mod,
                    torch_mod,
                    schedule_aware=schedule_aware_enabled,
                    total_steps=run_steps,
                )
                if extrap_ctrls:
                    xr = ExtrapolatedFBC(torch_mod, dual.replica, args.cache_extrapolate)
                    if xr.install():
                        extrap_ctrls.append(xr)
            else:
                dual.use_cache_context = False
            if motion_ctrl is not None:
                rep_motion = MotionGatedFFNController(torch_mod, dual.replica, args.motion_merge, throttle)
                if rep_motion.install():
                    MotionStepTracker(dual.replica, rep_motion).install()
                    motion_ctrl.replica_ctrl = rep_motion
            dual.install(tr_denoiser)
        else:
            if denoiser is not None and args.asymmetric_cfg != "off":
                asym_wrapper = AsymmetricCfgWrapper(denoiser, args.asymmetric_cfg)
                asym_wrapper.install()
            if denoiser is not None and args.cfg_cache != "off":
                cfg_wrapper = LateCfgCacheWrapper(torch_mod, denoiser, run_steps, args.cfg_cache, throttle)
                cfg_wrapper.install()
        if denoiser is not None and int(getattr(args, "cfg_steps", 0) or 0) > 0 and model_prof["guidance"] in ("batched", "dynamic"):
            # Batched guidance can't be cut by changing the scale (see CfgCutWrapper); halve the batch instead.
            cfg_cut_wrapper = CfgCutWrapper(torch_mod, tr_denoiser or denoiser)
            cfg_cut_wrapper.install()

        load_mark("speedups_setup")
        split_vae_handle = install_split_vae_decode(pipe, args, hw, torch_mod)
        load_mark("gpu2_decoder")
        vae_mod = getattr(pipe, "vae", None)
        orig_vae_decode = getattr(vae_mod, "decode", None) if vae_mod is not None else None
        if orig_vae_decode is not None and device == "cuda":
            def guarded_vae_decode(*a, **kw):
                if motion_ctrl is not None:
                    motion_ctrl.clear()
                if cfg_wrapper is not None:
                    cfg_wrapper.cached_uncond = None
                    cfg_wrapper.cached_batch_half = None
                if not decode_park_always():
                    # Decode first; free memory only if the decoder really runs out (see memory.safe_decode).
                    try:
                        return orig_vae_decode(*a, **kw)
                    except Exception as exc:
                        if not is_oom(exc):
                            raise
                        log("Decoder ran out of video memory; freeing the denoiser copies and trying again.")
                if split_vae_handle is not None and dual is not None and dual.device2.type == "cuda" and dual.replica is not None:
                    dual.replica.to("cpu")  # stays on the CPU: a later job rebuilds it
                    dual.neg_dev2 = None
                    with torch_mod.cuda.device(dual.device2):
                        torch_mod.cuda.empty_cache()
                torch_mod.cuda.empty_cache()
                parked = False
                if plan in ("none", "resident"):
                    _move_attrs(pipe, DENOISER_ATTRS, "cpu")  # noqa: F821 (closure runs before the `del pipe` at the end)
                    torch_mod.cuda.empty_cache()
                    parked = True
                try:
                    return orig_vae_decode(*a, **kw)
                finally:
                    if parked:
                        _move_attrs(pipe, DENOISER_ATTRS, device)  # noqa: F821 (closure runs before the `del pipe` at the end)

            vae_mod.decode = guarded_vae_decode
    load_s = time.perf_counter() - t_load0
    load_mark("other")
    load_parts = {k: v for k, v in load_parts.items() if v >= 0.05}
    log("Load breakdown: " + ", ".join(f"{k} {v:.1f}s" for k, v in load_parts.items()))

    return SimpleNamespace(
        asym_wrapper=asym_wrapper, base_weights=base_weights, cache_label=cache_label,
        cfg_cut_wrapper=cfg_cut_wrapper, cfg_wrapper=cfg_wrapper, compile_label=compile_label, denoiser=denoiser,
        device=device, dtype=dtype, dtype_reason=dtype_reason, dual=dual, expert2_label=expert2_label,
        extrap_ctrls=extrap_ctrls, family=family, fast_shards_enabled=fast_shards_enabled, frames=frames,
        height=height, initialized_cuda=initialized_cuda, is_video=is_video, kv_cache_ctrl=kv_cache_ctrl,
        load_parts=load_parts, load_s=load_s, lora_label=lora_label, max_mode=max_mode,
        model_parallel=model_parallel, model_prof=model_prof, motion_ctrl=motion_ctrl, nag_ctrl=nag_ctrl,
        out_h=out_h, out_w=out_w, pipe=pipe, plan=plan, prompt_cache_ctrl=prompt_cache_ctrl,
        quant_label=quant_label, rope_cache_ctrl=rope_cache_ctrl, run_steps=run_steps,
        sched_cache_ctrl=sched_cache_ctrl, sched_label=sched_label, seq_split_ctrl=seq_split_ctrl,
        shape_note=shape_note, sizes=sizes, spec=spec, split_vae_handle=split_vae_handle,
        step_cal_ctrls=step_cal_ctrls, storage_label=storage_label, te_int8_label=te_int8_label, throttle=throttle,
        tr_denoiser=tr_denoiser, up_factor=up_factor, vae_label=vae_label, width=width,
        te_variant=args._te_variant,
    )


def run_single_pass(mode: str, args, hw, torch_mod, diffusers_mod, np_mod, pil_image_mod):
    validate_edit_args(args)
    t_start = time.perf_counter()
    key = ready_key(mode, args)
    setup = take_ready(key, torch_mod) if SERVE_STATE["active"] else None
    reused = setup is not None
    if reused:
        log("Serve mode: same settings as the last clip, everything is still loaded.")
        args._te_variant = setup.te_variant
        if setup.prompt_cache_ctrl is not None:
            setup.prompt_cache_ctrl.set_prompt(args)
        if hasattr(setup.pipe.scheduler, "_ecto_seed"):
            setup.pipe.scheduler._ecto_seed = int(args.seed)
    else:
        setup = prepare_pass(mode, args, hw, torch_mod, diffusers_mod, keep_ready=key is not None)
    asym_wrapper = setup.asym_wrapper
    base_weights = setup.base_weights
    cache_label = setup.cache_label
    cfg_cut_wrapper = setup.cfg_cut_wrapper
    cfg_wrapper = setup.cfg_wrapper
    compile_label = setup.compile_label
    denoiser = setup.denoiser
    device = setup.device
    dtype = setup.dtype
    dtype_reason = setup.dtype_reason
    dual = setup.dual
    expert2_label = setup.expert2_label
    extrap_ctrls = setup.extrap_ctrls
    family = setup.family
    fast_shards_enabled = setup.fast_shards_enabled
    frames = setup.frames
    height = setup.height
    initialized_cuda = setup.initialized_cuda
    is_video = setup.is_video
    kv_cache_ctrl = setup.kv_cache_ctrl
    load_parts = setup.load_parts
    load_s = setup.load_s
    lora_label = setup.lora_label
    max_mode = setup.max_mode
    model_parallel = setup.model_parallel
    model_prof = setup.model_prof
    motion_ctrl = setup.motion_ctrl
    nag_ctrl = setup.nag_ctrl
    out_h = setup.out_h
    out_w = setup.out_w
    pipe = setup.pipe
    plan = setup.plan
    prompt_cache_ctrl = setup.prompt_cache_ctrl
    quant_label = setup.quant_label
    rope_cache_ctrl = setup.rope_cache_ctrl
    run_steps = setup.run_steps
    sched_cache_ctrl = setup.sched_cache_ctrl
    sched_label = setup.sched_label
    seq_split_ctrl = setup.seq_split_ctrl
    shape_note = setup.shape_note
    sizes = setup.sizes
    spec = setup.spec
    split_vae_handle = setup.split_vae_handle
    step_cal_ctrls = setup.step_cal_ctrls
    storage_label = setup.storage_label
    te_int8_label = setup.te_int8_label
    throttle = setup.throttle
    tr_denoiser = setup.tr_denoiser
    up_factor = setup.up_factor
    vae_label = setup.vae_label
    width = setup.width
    if reused:
        load_s, load_parts = time.perf_counter() - t_start, {}
    clean_encode, clean_decode = getattr(pipe, "encode_prompt", None), getattr(getattr(pipe, "vae", None), "decode", None)

    params = inspect.signature(pipe.__call__).parameters
    gen_device = "cpu" if device in ("cpu", "mps") else device
    call_kwargs = {
        "prompt": args.prompt,
        "num_inference_steps": run_steps,
        "generator": torch_mod.Generator(device=gen_device).manual_seed(args.seed),
    }
    if is_video and frames > 0:
        call_kwargs["num_frames"] = frames
    if height > 0 and "height" in params:
        call_kwargs["height"] = height
    if width > 0 and "width" in params:
        call_kwargs["width"] = width
    if args.guidance_scale > 0 and "guidance_scale" in params:
        call_kwargs["guidance_scale"] = args.guidance_scale
    if args.negative_prompt and "negative_prompt" in params:
        call_kwargs["negative_prompt"] = args.negative_prompt
    fps = args.fps if args.fps > 0 else (spec["fps"] if spec else 8)
    if spec and spec.get("frame_rate_kwarg") and "frame_rate" in params:
        call_kwargs["frame_rate"] = fps
    input_image = None
    if getattr(args, "image", ""):
        input_image = fit_image(load_rgb_image(args.image, pil_image_mod), width, height, pil_image_mod)
        set_conditioning(pipe, call_kwargs, [input_image], frames, width, height, pil_image_mod)
        log(f"Image-to-video: conditioning on {args.image} ({type(pipe).__name__}).")
    extend_chunks = int(getattr(args, "extend", 0) or 0)
    long_s = float(getattr(args, "long", 0) or 0)
    if long_s > 0 and extend_chunks == 0:
        kept_est = chunk_kept_estimate(frames, type(pipe).__name__ != "WanVACEPipeline")
        extend_chunks = extra_chunks_for(long_s, frames, kept_est, fps)
        log(f"Long clip: {long_s:.0f} s = {extend_chunks + 1} chunks of {frames} frames.")
    chunk_prompts = parse_chunk_prompts(getattr(args, "chunk_prompts", ""), args.prompt, extend_chunks + 1) if extend_chunks else []
    if chunk_prompts:
        call_kwargs["prompt"] = chunk_prompts[0]
    continue_src, continue_kept, vace_paste = None, 0, None
    if getattr(args, "continue_video", ""):
        if type(pipe).__name__ != "WanVACEPipeline":
            raise SystemExit("[ecto video] --continue-video needs the VACE model (--preset vace).")
        continue_src = read_video_rgb(args.continue_video, width, height, 100000, np_mod)
        tail = [pil_image_mod.fromarray(f) for f in continue_src[-max(1, (frames - 1) // 4):]]
        continue_kept = set_conditioning(pipe, call_kwargs, tail, frames, width, height, pil_image_mod)
        log(f"Continue: {Path(args.continue_video).name} ({len(continue_src)} frames) + about {frames - continue_kept} new frames.")
    region_job = None
    if getattr(args, "region_video", ""):
        if type(pipe).__name__ != "WanVACEPipeline":
            raise SystemExit("[ecto video] --region-video needs the VACE model (--preset vace).")
        region_src = read_video_rgb(args.region_video, width, height, 100000, np_mod)
        region_job = (region_src, parse_regions(getattr(args, "regions", "") or "[]", len(region_src)))
        if not region_job[1]:
            raise SystemExit("[ecto video] --region-video needs at least one region (--regions).")
        log(f"Region edit: {Path(args.region_video).name}, {len(region_src)} frames, {len(region_job[1])} region(s).")
    if getattr(args, "vace_video", ""):
        if type(pipe).__name__ != "WanVACEPipeline":
            raise SystemExit("[ecto video] --vace-video needs the VACE model (--preset vace).")
        src = read_video_rgb(args.vace_video, width, height, frames, np_mod)
        if src.shape[0] < frames:
            src = np_mod.concatenate([src, np_mod.repeat(src[-1:], frames - src.shape[0], axis=0)])
        bx, by, bw, bh = parse_vace_box(getattr(args, "vace_box", "") or "0,0,1,1")
        x0, y0 = int(bx * width), int(by * height)
        x1, y1 = max(x0 + 1, int((bx + bw) * width)), max(y0 + 1, int((by + bh) * height))
        masked = src.copy()
        masked[:, y0:y1, x0:x1] = 127  # VACE reads grey as "fill this in"
        m = np_mod.zeros((height, width), np_mod.uint8)
        m[y0:y1, x0:x1] = 255
        mask_img = pil_image_mod.fromarray(m, "L")
        call_kwargs["video"] = [pil_image_mod.fromarray(f) for f in masked]
        call_kwargs["mask"] = [mask_img] * frames
        # Afterwards everything outside the box is pasted back from the original, with a soft edge.
        from PIL import ImageFilter as _IF

        feather = max(2, min(width, height) // 40)
        soft = np_mod.asarray(mask_img.filter(_IF.GaussianBlur(feather)), dtype=np_mod.float32)[..., None] / 255.0
        vace_paste = (src, soft)
        log(f"Edit area: x {x0}-{x1}, y {y0}-{y1} of {width}x{height}, {frames} frames.")

    adaptive_prec = mode == "ecto" and args.adaptive_precision == "auto"
    timer = StageTimer(
        torch_mod, device, sync_steps=args.sync_steps,
        total_steps=run_steps, adaptive_precision=adaptive_prec, throttle=throttle,
    )
    state = {}
    timer.wrap(pipe, "encode_prompt", "text_encode_s")
    if getattr(pipe, "vae", None) is not None and device == "cuda" and plan in ("none", "resident"):
        # The prompt is encoded by now: the text encoder (6+ GB) leaves the GPU so decoding a long clip fits.
        _dec_before_park = pipe.vae.decode

        def _decode_parked(*a, **kw):
            park_text_encoders(pipe, torch_mod)  # noqa: F821 (closure runs before the `del pipe` at the end)
            return _dec_before_park(*a, **kw)

        pipe.vae.decode = _decode_parked
    if getattr(pipe, "vae", None) is not None:
        timer.wrap(pipe.vae, "decode", "vae_decode_s")
        if SERVE_STATE["active"]:
            _timed_decode = pipe.vae.decode

            def _decode_with_event(*a, **kw):
                if serve_cancel_requested():
                    raise _JobCancelled()  # stopped mid-steps: don't spend time decoding a clip nobody wants
                serve_event("stage", stage="decoding")
                return _timed_decode(*a, **kw)

            pipe.vae.decode = _decode_with_event
    lat_box, lat_restore = None, None
    if mode == "ecto" and getattr(args, "save_latents", False) and getattr(pipe, "vae", None) is not None:
        lat_box, lat_restore = [], pipe.vae.decode

        def _decode_keep(z, *a, **kw):
            lat_box.append(z.detach().to("cpu", copy=True))  # un-normalized latents, as every decoder takes them
            return lat_restore(z, *a, **kw)

        pipe.vae.decode = _decode_keep
    timer.cfg_steps = max(0, int(getattr(args, "cfg_steps", 0) or 0))
    timer.cfg_cut_wrapper = cfg_cut_wrapper
    if timer.cfg_steps and not (args.guidance_scale > 1.0 and "callback_on_step_end" in params):
        timer.cfg_steps = 0
    if "callback_on_step_end" in params:
        call_kwargs["callback_on_step_end"] = timer.step_callback(state)
    # Installed after any scheduler swap so step boundaries are tracked without GPU syncs.
    StepClock.install(pipe)

    if mode == "ecto":
        log(
            f"Plan: family={family or 'generic'} | {type(pipe).__name__} | dtype={str(dtype).replace('torch.', '')} "
            f"({dtype_reason}) | memory={plan} | components={sizes} | cache={cache_label or 'off'}"
            f"{' | prompt_cache=on' if prompt_cache_ctrl else ''}"
            f"{' | kv_cache=on' if kv_cache_ctrl else ''}"
            f"{' | rope_cache=on' if rope_cache_ctrl else ''}"
            f"{' | fast_shards=on' if fast_shards_enabled else ''}"
            f"{' | lora=' + lora_label if lora_label else ''}"
            f"{' | scheduler=' + sched_label if sched_label else ''}"
            f"{' | motion_merge=' + args.motion_merge if motion_ctrl else ''}"
            f"{' | asym_cfg=' + args.asymmetric_cfg if asym_wrapper else ''}"
            f"{' | cfg_cache=' + args.cfg_cache if cfg_wrapper else ''}"
            f"{' | auto_throttle=on' if args.auto_throttle else ''}"
            f"{' | quant=' + quant_label if quant_label else ''}"
            f"{' | compile=' + compile_label if compile_label else ''}"
        )
        if max_mode:
            log(
                f"Max mode: guidance on {'2 devices (' + str(dual.device2) + ' replica)' if dual else '1 device'}"
                f"{' | model_parallel=' + str(model_parallel.dev1) + f' ({model_parallel.end_idx - model_parallel.split_idx}/{len(model_parallel.blocks)} blocks)' if model_parallel else ''}"
                f"{' | seq_parallel=' + str(seq_split_ctrl.dev2) if seq_split_ctrl else ''}"
                f"{' | split_vae=' + split_vae_handle['stats']['device2'] if split_vae_handle else ''}, "
                f"{torch_mod.get_num_threads()} CPU threads, VRAM reserve {min(args.reserve_gb, 2.0)} GB"
            )
        log(f"Shape: {frames if is_video else 1} frames @ {width or 'default'}x{height or 'default'}, {fps} fps, {run_steps} steps")
        if shape_note:
            log(f"Adjusted to valid sizes: {shape_note}")

    # #3 sparse attention / #7 head pruning: video self-attention routed through Ecto's controllers.
    sparse_ctrl = pruner = None
    attn_hook_handles = []
    if mode == "ecto" and denoiser is not None:
        if getattr(args, "sparse_attn", "off") != "off":
            tc = int(getattr(pipe, "vae_scale_factor_temporal", 4) or 4)
            latent_frames = (frames - 1) // tc + 1 if is_video and frames > 0 else 0
            dense = getattr(args, "sparse_dense_steps", -1)
            dense = max(1, round(0.1 * run_steps)) if dense is None or dense < 0 else int(dense)
            dense = min(dense, max(0, run_steps - 1))
            sparse_ctrl = SparseAttention(torch_mod, window=int(args.sparse_window), anchor_frames=int(args.sparse_anchor),
                                          mode=args.sparse_attn, dense_steps=dense, keep_mass=float(args.sparse_keep),
                                          latent_frames=latent_frames)
            log(f"Sparse attention: {args.sparse_attn}, +-{args.sparse_window} latent frames + {args.sparse_anchor} anchor, "
                f"first {dense} step(s) dense, {latent_frames} latent frames.")
        if float(getattr(args, "prune_heads", 0) or 0) > 0:
            pruner = HeadPruner(torch_mod, denoiser, float(args.prune_heads))
            log(f"Head pruning: skipping {pruner.pruned} of {getattr(pruner, 'total', 0)} self-attention heads (lowest weight importance).")
        ctrls = [c for c in (sparse_ctrl, pruner) if c is not None]
        if ctrls:
            attn_hook_handles += install_block_layer_hooks(denoiser, ctrls)
            if dual is not None:
                attn_hook_handles += install_block_layer_hooks(dual.replica, ctrls)

    step_profiler = None
    if mode == "ecto" and getattr(args, "profile", False):
        step_profiler = StepProfiler(torch_mod, pipe, device, start_step=min(3, max(1, run_steps - 2)),
                                     active=max(1, min(3, run_steps - 2)))
        if not step_profiler.install():
            step_profiler = None
    log(f"Stage 3/3: Running inference ({_mem_debug_str(torch_mod)})")
    serve_event("stage", stage="generating")
    if device == "cuda":
        for dev_idx in range(max(1, torch_mod.cuda.device_count())):
            torch_mod.cuda.reset_peak_memory_stats(dev_idx)
    timer.sync()
    t_gen0 = time.perf_counter()
    attn_ctx = fast_attention_context(torch_mod, hw, args.attn) if mode == "ecto" else nullcontext("baseline")
    phase_info = {}
    try:
        phased = mode == "ecto" and (int(getattr(args, "coarse_steps", 0) or 0) > 0 or int(getattr(args, "refine_steps", 0) or 0) > 0)
        if phased and extend_chunks > 0:
            raise SystemExit("[ecto video] --coarse-steps / --refine-steps can't be combined with --extend yet.")
        with torch_mod.inference_mode(), attn_ctx as active_attn, ecto_attention_patch(torch_mod, sparse_ctrl, pruner):
            multi_call = (extend_chunks > 0 or phased or region_job is not None
                          or (mode == "ecto" and int(getattr(args, "drafts", 1) or 1) > 1))
            if multi_call and getattr(pipe, "encode_prompt", None) is not None:
                # Same prompt for every chunk: encode once. (Low-VRAM paths free the text encoder after
                # the first encode, so a second encode would find it gone.)
                _orig_encode, _memo = pipe.encode_prompt, {}

                need_cfg = phased and float(getattr(args, "refine_guidance", 0) or 0) > 1.0 and int(getattr(args, "refine_steps", 0) or 0) > 0

                def _encode_once(*a, **kw):
                    # Keyed by the prompt: long clips (one prompt per chunk) and region edits (one per pass) differ.
                    key = repr((kw.get("prompt", a[0] if a else None), kw.get("negative_prompt")))
                    if key not in _memo:
                        if need_cfg and "do_classifier_free_guidance" in kw:
                            kw["do_classifier_free_guidance"] = True  # refine needs the negative prompt too
                        _memo[key] = _orig_encode(*a, **kw)
                    return _memo[key]

                pipe.encode_prompt = _encode_once
                restore_encode = _orig_encode
            else:
                restore_encode = None
            def call_pipe(kw):
                if sparse_ctrl is not None:
                    sparse_ctrl.base = StepClock.value  # sparse/dense steps count from this generation's start
                return pipe(**kw)  # noqa: F821 (closure runs before the `del pipe` at the end)

            def reset_caches():
                for d in (tr_denoiser, getattr(dual, "replica", None) if dual is not None else None):
                    fn = getattr(d, "_reset_stateful_cache", None)
                    if fn is not None:
                        try:
                            fn()
                        except Exception as _exc:
                            _quiet(_exc, "run_single_pass")
                for cal in step_cal_ctrls:
                    cal.states, cal._base, cal._step = {}, None, None

            draft_resume, draft_k = None, 0
            if mode == "ecto" and int(getattr(args, "drafts", 1) or 1) > 1 and extend_chunks == 0:
                best_seed, draft_resume, draft_k = pick_best_draft(call_pipe, pipe, call_kwargs, args, torch_mod,
                                                                   gen_device, reset_caches, phase_info)
                call_kwargs["generator"] = torch_mod.Generator(device=gen_device).manual_seed(best_seed)
            if phased and int(getattr(args, "refine_steps", 0) or 0) > 0:
                result = run_draft_and_refine(call_pipe, pipe, call_kwargs, args, torch_mod, diffusers_mod,
                                              spec["res_mult"] if spec else 16, gen_device, reset_caches, base_weights, phase_info)
            elif phased:
                result = run_coarse_to_fine(call_pipe, pipe, call_kwargs, args, torch_mod, spec["res_mult"] if spec else 16,
                                            gen_device, reset_caches, phase_info)
            elif region_job is not None:
                edited = run_region_edit(call_pipe, call_kwargs, region_job[0], region_job[1], frames, width, height,
                                         np_mod, pil_image_mod, log=log, event=serve_event,
                                         base_negative=call_kwargs.get("negative_prompt", ""))
                result = SimpleNamespace(frames=[edited])
            elif mode == "ecto" and getattr(args, "init_video", ""):
                result = run_from_init_video(call_pipe, pipe, call_kwargs, args, torch_mod, gen_device, phase_info, np_mod)
            elif draft_resume is not None:
                undo_start = _start_schedule_at(pipe.scheduler, draft_k)
                try:
                    result = call_pipe(dict(call_kwargs, latents=draft_resume))
                finally:
                    undo_start()
            else:
                result = call_pipe(call_kwargs)
            if vace_paste is not None:
                gen = frames_to_uint8_list(_result_frames(result), np_mod, pil_image_mod)
                orig, alpha = vace_paste
                out = [(orig[i].astype(np_mod.float32) * (1 - alpha) + g.astype(np_mod.float32) * alpha).round().astype(np_mod.uint8)
                       for i, g in enumerate(gen[: len(orig)])]
                result = SimpleNamespace(frames=[out])
            if continue_src is not None:
                new = frames_to_uint8_list(_result_frames(result), np_mod, pil_image_mod)
                joined = [f for f in continue_src] + new[continue_kept:]
                log(f"Continue: joined {len(continue_src)} + {len(new) - continue_kept} frames = {len(joined)}.")
                result = SimpleNamespace(frames=[joined])
            if extend_chunks > 0:
                # Continue the clip chunk by chunk from its own last frames (long video).
                joiner = ChunkJoiner(frames_to_uint8_list(_result_frames(result), np_mod, pil_image_mod), np_mod,
                                     drift_guard=float(getattr(args, "drift_guard", 0.5)))
                previews = bool(getattr(args, "chunk_previews", False)) or bool(SERVE_STATE.get("active"))  # Studio shows each chunk

                def _preview(i):
                    if previews:
                        path = str(Path(args.output).with_suffix(f".chunk{i:02d}.mp4"))
                        write_video(joiner.chunk(i), path, fps, pil_image_mod, prefer_nvenc=(device == "cuda"))
                        serve_event("chunk", index=i, total=extend_chunks + 1, file=Path(path).name)

                _preview(0)
                for chunk in range(1, extend_chunks + 1):
                    serve_event("stage", stage=f"extending {chunk}/{extend_chunks}")
                    tail = [pil_image_mod.fromarray(f) for f in joiner.tail(max(1, (frames - 1) // 4))]
                    for k in ("image", "video", "mask"):
                        call_kwargs.pop(k, None)
                    kept = set_conditioning(pipe, call_kwargs, tail, frames, width, height, pil_image_mod)
                    if chunk_prompts:
                        call_kwargs["prompt"] = chunk_prompts[chunk]
                    call_kwargs["generator"] = torch_mod.Generator(device=gen_device).manual_seed(args.seed + chunk)
                    t_chunk = time.perf_counter()
                    nxt = frames_to_uint8_list(_result_frames(call_pipe(call_kwargs)), np_mod, pil_image_mod)
                    joiner.add(nxt, kept)  # the first `kept` frames re-render the conditioning frames: cross-faded
                    log(f"Extended chunk {chunk}/{extend_chunks} in {time.perf_counter() - t_chunk:.1f}s: "
                        f"{len(joiner.frames)} frames so far.")
                    _preview(chunk)
                result = SimpleNamespace(frames=[joiner.frames])
    except Exception as exc:
        log(f"Stage 3/3 FAILED after {time.perf_counter() - t_gen0:.1f}s: {exc!r} ({_mem_debug_str(torch_mod)})")
        raise
    finally:
        timer.restore()
        if lat_restore is not None:
            pipe.vae.decode = lat_restore
        for h in attn_hook_handles:
            h.remove()
        if locals().get("restore_encode") is not None:
            pipe.encode_prompt = restore_encode
    timer.sync()
    gen_s = time.perf_counter() - t_gen0
    log(f"Stage 3/3 complete in {gen_s:.1f}s ({_mem_debug_str(torch_mod)})")
    for cal in step_cal_ctrls:
        cal.finish()
    profile_result = step_profiler.finish() if step_profiler is not None else None
    if step_cal_ctrls and not step_cal_ctrls[0].calibrate:
        st0 = step_cal_ctrls[0].stats()
        log(f"Calibrated skip: reused {st0['skipped_block_passes']} of "
            f"{st0['skipped_block_passes'] + st0['computed_block_passes']} model passes.")

    if "non_finite_step" in state:
        raise SystemExit(
            f"[ecto video] Latents became NaN/Inf at step {state['non_finite_step']} with "
            f"{str(dtype).replace('torch.', '')}. Retry with --precision fp32 (slower) or a bf16-native GPU."
        )

    if device == "cuda":
        peak_vram_per_gpu_mb = [
            round(torch_mod.cuda.max_memory_allocated(dev_idx) / (1024**2), 1)
            for dev_idx in range(max(1, torch_mod.cuda.device_count()))
        ]
        peak_vram_mb = max(peak_vram_per_gpu_mb)
    else:
        peak_vram_per_gpu_mb = []
        peak_vram_mb = 0.0
    raw_frames = getattr(result, "frames", None)
    if raw_frames is None:
        raw_frames = getattr(result, "images", None)
    if raw_frames is None:
        raw_frames = result[0]
    audio_track = getattr(result, "audio", None) if spec and spec.get("audio") else None
    frames_u8 = frames_to_uint8_list(raw_frames, np_mod, pil_image_mod)
    upscale_info = None
    if up_factor > 1 and frames_u8:
        t_up0 = time.perf_counter()
        gen_hw = (width, height)
        frames_u8, up_method = upscale_frames(frames_u8, out_h, out_w, args.upscaler, torch_mod, np_mod, pil_image_mod, device)
        if device == "cuda":
            torch_mod.cuda.synchronize()
        upscale_s = time.perf_counter() - t_up0
        gen_s += upscale_s  # the finished video includes the upscale
        height, width = out_h, out_w
        upscale_info = {"factor": up_factor, "method": up_method, "generated": f"{gen_hw[0]}x{gen_hw[1]}", "upscale_s": round(upscale_s, 2)}

    post_info = None
    quality_info = None
    if mode == "ecto" and frames_u8 and getattr(args, "quality_check", "on") != "off":
        try:
            quality_info = quality_report(frames_u8, np_mod)
            if getattr(args, "judge", "off") == "final":
                pick = [frames_u8[0], frames_u8[len(frames_u8) // 2], frames_u8[-1]]
                jd = Judge(torch_mod, getattr(args, "draft_judge", "") or DEFAULT_JUDGE, getattr(args, "local_files_only", False))
                quality_info["judge"] = jd.judge(pick, args.prompt, unwanted_concepts(getattr(args, "negative_prompt", "")))
                jd.close()
                j = quality_info["judge"]
                if j.get("unwanted_what") and j["unwanted"] >= 0.5:
                    quality_info["warnings"].append(f"'{j['unwanted_what']}' appears although it was not wanted ({j['unwanted']:.2f})")
            q = quality_info
            log(f"Quality check: sharpness {q['sharpness']}, burnt/crushed {q['clipped_pct']}%, saturation {q['saturation']}, "
                f"motion {q['motion']}" + (f", prompt match {q['judge']['match']:.3f}" if "judge" in q else ""))
            for w in q["warnings"]:
                log(f"Quality warning: {w}")
            q["fixes"] = quality_fixes(q)
        except Exception as exc:
            log(f"Quality check skipped ({str(exc).splitlines()[0][:120]})")
    if mode == "ecto" and frames_u8 and (int(getattr(args, "interpolate", 1) or 1) > 1 or getattr(args, "grain", 0) > 0 or getattr(args, "sharpen", 0) > 0):
        t_pp0 = time.perf_counter()
        frames_u8, interp_used = interpolate_frames(frames_u8, int(args.interpolate), args.interpolator, np_mod)
        if interp_used and not getattr(args, "_frame_traded", False):
            fps = fps * int(args.interpolate)  # (frame trade keeps the fps: the in-betweens restore the length)
        frames_u8 = finish_frames(frames_u8, float(args.grain), float(args.sharpen), np_mod, pil_image_mod, seed=args.seed)
        pp_s = time.perf_counter() - t_pp0
        gen_s += pp_s
        post_info = {"interpolate": int(args.interpolate) if interp_used else 1, "interpolator": interp_used,
                     "grain": args.grain, "sharpen": args.sharpen, "seconds": round(pp_s, 2), "fps": fps}

    base_out = Path(args.output)
    out_file = str(base_out.with_name(f"baseline_{base_out.name}")) if mode == "baseline" else str(base_out)
    t_exp0 = time.perf_counter()
    serve_event("stage", stage="saving")
    saved_path = write_video(frames_u8, out_file, fps, pil_image_mod, prefer_nvenc=(device == "cuda"))
    if audio_track is not None:
        rate = int(getattr(getattr(getattr(pipe, "vocoder", None), "config", None), "output_sampling_rate", 24000) or 24000)
        if mux_audio(saved_path, audio_track[0] if isinstance(audio_track, (list, tuple)) else audio_track, rate, np_mod):
            log(f"Soundtrack added ({rate} Hz).")
    export_s = time.perf_counter() - t_exp0
    total_s = time.perf_counter() - t_start  # what the person waits: set-up, generation and the written file
    latents_path = None
    if lat_box:
        if len(lat_box) == 1:
            latents_path = save_clip_latents(lat_box[0], saved_path, args, family, fps, torch_mod)
            log(f"Latents saved for Sharpen: {latents_path}")
        else:
            log(f"Latents not saved: this clip was decoded in {len(lat_box)} parts (extend).")
    audio_info = None
    if mode == "ecto" and getattr(args, "audio", "off") == "mmaudio" and is_video:
        serve_event("stage", stage="audio")
        audio_info = add_audio_mmaudio(saved_path, args.audio_prompt or args.prompt, len(frames_u8) / max(1, fps))
        if audio_info.get("seconds"):
            gen_s += audio_info["seconds"]

    step_ms = []
    if timer.step_marks:
        # The first step is timed from the end of text encoding, so one-time warm-up costs show up there.
        t_first = timer.ends.get("text_encode_s")
        marks = ([t_first] if t_first is not None and t_first < timer.step_marks[0] else []) + timer.step_marks
        step_ms = [round((b - a) * 1000.0, 1) for a, b in zip(marks, marks[1:])]
        if len(step_ms) >= 2 and len(step_ms) <= 64:
            rest = sorted(step_ms[1:])[len(step_ms[1:]) // 2]
            note = (f" -> step 1 is {step_ms[0] / max(rest, 1.0):.1f}x a normal step: one-time warm-up"
                    if step_ms[0] > 2.0 * rest else "")
            log(f"Step times (s): {', '.join(f'{x / 1000:.1f}' for x in step_ms)}{note}")
    encode_s = timer.totals.get("text_encode_s", 0.0)
    decode_s = timer.totals.get("vae_decode_s", 0.0)
    denoise_s = max(0.0, gen_s - encode_s - decode_s)

    pipe_name = type(pipe).__name__
    dual_stats = dict(dual.stats) if dual is not None else None
    model_parallel_stats = model_parallel.stats() if model_parallel is not None else None
    seq_split_stats = seq_split_ctrl.stats() if seq_split_ctrl is not None else None
    prefetch_obj = getattr(pipe, "_ecto_prefetcher", None)
    prefetch_stats = prefetch_obj.stats() if prefetch_obj is not None else None
    prompt_cache_stats = prompt_cache_ctrl.stats() if prompt_cache_ctrl is not None else None
    kv_cache_stats = kv_cache_ctrl.stats() if kv_cache_ctrl is not None else None
    rope_cache_stats = rope_cache_ctrl.stats() if rope_cache_ctrl is not None else None
    sched_cache_stats = sched_cache_ctrl.stats() if sched_cache_ctrl is not None else None
    cfg_skipped = cfg_wrapper.skipped_uncond if cfg_wrapper is not None else 0
    asym_calls = asym_wrapper.shallow_uncond_calls if asym_wrapper is not None else 0
    motion_stats = motion_ctrl.stats() if motion_ctrl is not None else None
    split_vae_stats = dict(split_vae_handle["stats"]) if split_vae_handle is not None else None
    has_text_encoder = any(getattr(pipe, a, None) is not None for a in TEXT_ENCODER_ATTRS)
    if key is not None and dual is None and model_parallel is None and plan in ("none", "resident") and has_text_encoder:
        # Drop this job's timers and hooks, then keep the whole set-up for the next clip.
        if clean_encode is not None:
            pipe.encode_prompt = clean_encode
        if clean_decode is not None:
            pipe.vae.decode = clean_decode
        SERVE_STATE["ready"] = (key, setup)
        del pipe
    else:
        if dual is not None:
            dual.close()
        del pipe, denoiser, tr_denoiser, dual, seq_split_ctrl, clean_encode, clean_decode
        release_ready(setup, torch_mod)

    return {
        "mode": mode,
        "pipeline": pipe_name,
        "family": family,
        "dtype": str(dtype).replace("torch.", ""),
        "memory_plan": plan,
        "prefetch": prefetch_stats,
        "prompt_cache": prompt_cache_stats,
        "kv_cache": kv_cache_stats,
        "nag": nag_ctrl.stats() if nag_ctrl is not None else None,
        "rope_cache": rope_cache_stats,
        "schedule_cache": sched_cache_stats,
        "fast_shards": fast_shards_enabled,
        "multi_cuda_contexts": len(initialized_cuda),
        "lora": lora_label,
        "scheduler": sched_label,
        "attn": active_attn,
        "cache": cache_label,
        "step_skip": step_cal_ctrls[0].stats() if step_cal_ctrls else None,
        "profile": profile_result,
        "phases": phase_info or None,
        "sparse_attn": sparse_ctrl.stats() if sparse_ctrl is not None else None,
        "head_pruning": pruner.stats() if pruner is not None else None,
        "cfg_cache": args.cfg_cache if cfg_wrapper else "off",
        "cfg_skipped": cfg_skipped,
        "cfg_steps": state.get("cfg_cut_at"),
        "cfg_halved_calls": cfg_cut_wrapper.halved_calls if cfg_cut_wrapper is not None else None,
        "model_profile": model_prof,
        "expert2": expert2_label,
        "text_encoder": te_int8_label,
        "vram_limit_gb": getattr(args, "vram_limit", 0.0) or None,
        "upscale": upscale_info,
        "post": post_info,
        "quality": quality_info,
        "audio": audio_info,
        "cache_predicted_steps": sum(x.predicted for x in extrap_ctrls) if extrap_ctrls else None,
        "asymmetric_cfg": args.asymmetric_cfg if asym_wrapper else "off",
        "asymmetric_uncond_calls": asym_calls,
        "motion_merge": motion_stats,
        "auto_throttle": throttle.summary() if args.auto_throttle else None,
        "adaptive_precision": adaptive_prec,
        "model_parallel": model_parallel_stats,
        "sequence_parallel": seq_split_stats,
        "split_vae": split_vae_stats,
        "vae": vae_label,
        "quantize": quant_label,
            "storage": storage_label,
        "compile": compile_label,
        "components_gb": sizes,
        "is_video": is_video,
        "frames": len(frames_u8),
        "width": int(frames_u8[0].shape[1]) if frames_u8 else 0,
        "height": int(frames_u8[0].shape[0]) if frames_u8 else 0,
        "fps": fps,
        "steps": run_steps,
        "load_s": round(load_s, 2),
        "load_breakdown": load_parts,
        "gen_s": round(gen_s, 2),
        "total_s": round(total_s, 2),
        "reused_setup": reused,
        "text_encode_s": round(encode_s, 2),
        "denoise_s": round(denoise_s, 2),
        "vae_decode_s": round(decode_s, 2),
        "export_s": round(export_s, 2),
        "step_ms": step_ms,
        "peak_vram_mb": peak_vram_mb,
        "peak_vram_per_gpu_mb": peak_vram_per_gpu_mb,
        "active_gpus": 2 if (dual_stats is not None or model_parallel_stats is not None or seq_split_stats is not None or split_vae_stats is not None) else (1 if device == "cuda" else 0),
        "run_mode": args.mode if mode == "ecto" else "baseline",
        "dual_device": dual_stats,
        "motion_score": compute_motion_score(frames_u8, np_mod) if getattr(args, "quality_check", "on") != "off" else None,
        "saved_path": saved_path,
        "latents_path": latents_path,
        "_frames_u8": frames_u8,
    }
