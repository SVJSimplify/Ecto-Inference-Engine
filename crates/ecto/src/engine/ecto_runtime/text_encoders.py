"""Prompt embedding cache and int8 text encoders."""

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
    DENOISER_ATTRS,
    GB,
    TEXT_ENCODER_ATTRS,
    _map_tensors,
    _quiet,
    ecto_home,
    log,
)
from .local_models import (  # noqa: F401
    _resolve_local_model_dir,
)
from .lora import (  # noqa: F401
    fetch_weight_file,
    lora_specs,
    resolve_lora_ref,
)

def _pack_tensors_cpu(obj, torch_mod):
    if isinstance(obj, torch_mod.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, tuple):
        return tuple(_pack_tensors_cpu(x, torch_mod) for x in obj)
    if isinstance(obj, list):
        return [_pack_tensors_cpu(x, torch_mod) for x in obj]
    if isinstance(obj, dict):
        return {k: _pack_tensors_cpu(v, torch_mod) for k, v in obj.items()}
    return obj


def _unpack_tensors_device(obj, target_dev, torch_mod):
    if isinstance(obj, torch_mod.Tensor):
        return obj.to(target_dev)
    if isinstance(obj, tuple):
        return tuple(_unpack_tensors_device(x, target_dev, torch_mod) for x in obj)
    if isinstance(obj, list):
        return [_unpack_tensors_device(x, target_dev, torch_mod) for x in obj]
    if isinstance(obj, dict):
        return {k: _unpack_tensors_device(v, target_dev, torch_mod) for k, v in obj.items()}
    return obj


def _normalize_prompt_key(text: str) -> str:
    if os.environ.get("ECTO_GLOBAL_CACHE", "1") == "0":
        return text
    return " ".join((text or "").strip().split())


def _prompt_cache_dir() -> Path:
    base_dir = os.environ.get("ECTO_PROMPT_CACHE_DIR") or str(
        Path(os.environ.get("ECTO_HOME", str(Path.home() / ".ecto"))) / "prompt_cache"
    )
    return Path(base_dir)


def _update_prompt_index(cache_dir: Path, entry_key: str, meta: dict):
    index_path = cache_dir / "prompt_index.json"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        data = {}
        if index_path.is_file():
            try:
                loaded = json.loads(index_path.read_text())
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {}
        existing = data.get(entry_key) or {}
        hits = int(existing.get("hits", 0)) + int(meta.pop("hit_inc", 0))
        data[entry_key] = {**existing, **meta, "hits": hits, "updated_at": int(time.time())}
        tmp_path = cache_dir / f".prompt_index.{os.getpid()}.tmp"
        tmp_path.write_text(json.dumps(data, indent=2))
        os.replace(tmp_path, index_path)
    except Exception as _exc:
        _quiet(_exc, "_update_prompt_index")


def _prompt_cache_path(model_ref: str, pipe_name: str, dtype, args) -> tuple[Path, str]:
    cache_dir = _prompt_cache_dir()
    norm_prompt = _normalize_prompt_key(args.prompt)
    norm_neg = _normalize_prompt_key(args.negative_prompt)
    payload = json.dumps(
        {
            "v": 1,
            "model": str(model_ref),
            "pipe": str(pipe_name),
            "dtype": str(dtype),
            "prompt": norm_prompt,
            "negative_prompt": norm_neg,
            "guidance_scale": float(args.guidance_scale),
            "te": getattr(args, "_te_variant", "fp"),
        },
        sort_keys=True,
    ).encode("utf-8")
    key = hashlib.sha256(payload).hexdigest()
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("invalid prompt cache key")
    return cache_dir / f"{key}.pt", key


def _neg_prompt_cache_path(model_ref: str, pipe_name: str, dtype, args) -> tuple[Path, str]:
    cache_dir = _prompt_cache_dir()
    norm_neg = _normalize_prompt_key(args.negative_prompt)
    payload = json.dumps(
        {
            "v": 1,
            "kind": "neg_prompt",
            "model": str(model_ref),
            "pipe": str(pipe_name),
            "dtype": str(dtype),
            "negative_prompt": norm_neg,
        },
        sort_keys=True,
    ).encode("utf-8")
    key = hashlib.sha256(payload).hexdigest()
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("invalid negative prompt cache key")
    return cache_dir / f"neg_{key}.pt", key


# ---------------------------------------------------------------- int8 text encoder (low VRAM / low RAM)

_TE_LINEAR_SUFFIXES = (".q.weight", ".k.weight", ".v.weight", ".o.weight", ".wi.weight", ".wi_0.weight", ".wi_1.weight", ".wo.weight")


def _int8_linear_cls(torch_mod):
    nn, F = torch_mod.nn, torch_mod.nn.functional

    class Int8Linear(nn.Module):
        """Weight-only int8 linear: int8 weights + one fp16 scale per output row, dequantized per call."""

        def __init__(self, in_features, out_features):
            super().__init__()
            self.in_features, self.out_features = in_features, out_features
            self.register_buffer("weight", torch_mod.empty(out_features, in_features, dtype=torch_mod.int8))
            self.register_buffer("int8_scale", torch_mod.empty(out_features, dtype=torch_mod.float16))

        def forward(self, x):
            w = self.weight.to(x.dtype) * self.int8_scale.to(x.dtype)[:, None]
            return F.linear(x, w)

    return Int8Linear


def _text_encoder_dir(args) -> Path:
    resolved, is_local = _resolve_local_model_dir(args.model, local_only=getattr(args, "local_files_only", False))
    if is_local and (Path(resolved) / "text_encoder").is_dir():
        return Path(resolved) / "text_encoder"
    from huggingface_hub import snapshot_download

    root = snapshot_download(args.model, allow_patterns=["text_encoder/*"], local_files_only=getattr(args, "local_files_only", False))
    return Path(root) / "text_encoder"


def build_int8_text_encoder(args, torch_mod):
    """Quantize the text encoder to int8 once (streamed shard by shard, so peak RAM stays near the int8 size),
    cache it under ~/.ecto/cache/te_int8, and build the model directly from the cache on later runs."""
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from transformers import AutoConfig, T5EncoderModel, UMT5EncoderModel

    te_dir = _text_encoder_dir(args)
    cfg = AutoConfig.from_pretrained(te_dir)
    cls = UMT5EncoderModel if cfg.model_type == "umt5" else T5EncoderModel
    key = hashlib.sha256(f"v1|{args.model}|{te_dir.resolve()}".encode()).hexdigest()[:24]
    cache = ecto_home() / "cache" / "te_int8" / f"{key}.safetensors"
    if not cache.is_file():
        t0 = time.perf_counter()
        log(f"Quantizing text encoder to int8 once ({te_dir}) -> {cache}")
        out = {}
        for shard in sorted(te_dir.glob("*.safetensors")):
            with safe_open(str(shard), "pt") as sf:
                for k in sf.keys():
                    t = sf.get_tensor(k)
                    if t.ndim == 2 and k.endswith(_TE_LINEAR_SUFFIXES):
                        w = t.float()
                        scale = w.abs().amax(dim=1).clamp_min(1e-8) / 127.0
                        out[k] = torch_mod.round(w / scale[:, None]).clamp_(-127, 127).to(torch_mod.int8).contiguous()
                        out[k[: -len("weight")] + "int8_scale"] = scale.to(torch_mod.float16)
                        del w
                    else:
                        out[k] = t.to(torch_mod.float16).contiguous()
                    del t
        if not out:
            raise RuntimeError(f"no safetensors weights in {te_dir}")
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".part")
        save_file(out, str(tmp))
        tmp.replace(cache)
        del out
        log(f"int8 text encoder cached in {time.perf_counter() - t0:.0f}s ({cache.stat().st_size / GB:.2f} GB).")
    from accelerate import init_empty_weights

    Int8Linear = _int8_linear_cls(torch_mod)
    sd = load_file(str(cache))
    with init_empty_weights():
        model = cls(cfg)
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, torch_mod.nn.Linear) and f"{full}.int8_scale" in sd:
                setattr(mod, child_name, Int8Linear(child.in_features, child.out_features))
    model.load_state_dict(sd, strict=False, assign=True)
    model.tie_weights()
    left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.is_meta]
    if left:
        raise RuntimeError(f"int8 text encoder missing weights: {left[:4]}")
    model.eval()
    return model


_TEXT_ENCODER_KEY_HINTS = ("text_encoder", "lora_te", "encoder.block.", "shared.weight")


def _loras_touch_text_encoder(args) -> bool:
    """True unless every LoRA is already on disk and has no text-encoder weights. Video LoRAs (CausVid,
    Lightning) only patch the denoiser, so a cached prompt can skip the 6 GB text encoder for them too."""
    try:
        from safetensors import safe_open
    except Exception:
        return True
    for ref, _scale in lora_specs(args):
        try:
            src, weight = resolve_lora_ref(ref)
            path = Path(src) if Path(src).is_file() else fetch_weight_file(f"{src}::{weight}", local_only=True) if weight else None
            if path is None or not Path(path).is_file():
                return True
            with safe_open(str(path), framework="pt") as f:
                if any(h in k.lower() for k in f.keys() for h in _TEXT_ENCODER_KEY_HINTS):
                    return True
        except Exception:
            return True
    return False


def _detect_skippable_text_encoders(diffusers_mod, torch_mod, args, dtype):
    if getattr(args, "prompt_cache", "auto") == "off":
        return None
    if getattr(args, "lora", "") and _loras_touch_text_encoder(args):
        return None
    p = Path(args.model)
    if p.is_file() and p.suffix.lower() in (".safetensors", ".ckpt", ".pt", ".bin"):
        return None
    try:
        resolved_ref, is_local = _resolve_local_model_dir(args.model, local_only=getattr(args, "local_files_only", False))
        cfg = diffusers_mod.DiffusionPipeline.load_config(resolved_ref, local_files_only=(getattr(args, "local_files_only", False) or is_local))
        pipe_name = cfg.get("_class_name")
        if not pipe_name:
            return None
        cache_path, _ = _prompt_cache_path(args.model, pipe_name, dtype, args)
        if not cache_path.is_file():
            return None
        # Verify the cached prompt tensor file loads cleanly before skipping text_encoder shards.
        loaded = torch_mod.load(str(cache_path), map_location="cpu", weights_only=True)
        # A refine pass runs with guidance: it needs negative embeds a no-guidance cache entry lacks.
        needs_neg = getattr(args, "nag", "off") == "on" or float(getattr(args, "guidance_scale", 0) or 0) > 1.0 or (
            int(getattr(args, "refine_steps", 0) or 0) > 0 and float(getattr(args, "refine_guidance", 0) or 0) > 1.0)
        if needs_neg and isinstance(loaded, tuple) and len(loaded) in (2, 4) and loaded[1 if len(loaded) == 2 else 2] is None:
            neg_path, _ = _neg_prompt_cache_path(args.model, pipe_name, dtype, args)
            if not neg_path.is_file():
                return None
        skip = {attr: None for attr in TEXT_ENCODER_ATTRS if attr in cfg}
        return skip or None
    except Exception:
        return None


class PromptEmbeddingCache:
    """Wave 3: Caches normalized global text-encoder embeddings (full + cross-prompt negative embeddings) on disk."""

    def __init__(self, pipe, torch_mod, model_ref: str, dtype, default_device: str, args):
        self.pipe = pipe
        self.torch = torch_mod
        self.model_ref = model_ref
        self.dtype = dtype
        self.default_device = default_device
        self.set_prompt(args)

    def set_prompt(self, args):
        """Point the cache at this clip's prompt (a ready set-up serves many)."""
        self.prompt_preview = _normalize_prompt_key(args.prompt)[:80]
        self.prompt_full = args.prompt
        self.hit = False
        self.neg_hit = False
        self.saved = False
        pipe_name = type(self.pipe).__name__
        self.cache_path, self.key = _prompt_cache_path(self.model_ref, pipe_name, self.dtype, args)
        self.neg_cache_path, self.neg_key = _neg_prompt_cache_path(self.model_ref, pipe_name, self.dtype, args)
        self.cache_dir = self.cache_path.parent

    def _with_negative(self, loaded, kw):
        """A cache entry written by a no-guidance run (e.g. a few-step draft) holds no negative embeds.
        When this call needs them (guidance on, e.g. a refine pass), fill them from the negative cache,
        or return None so the caller encodes for real."""
        if not kw.get("do_classifier_free_guidance") or not isinstance(loaded, tuple) or len(loaded) not in (2, 4):
            return loaded
        neg_i = 1 if len(loaded) == 2 else 2
        if loaded[neg_i] is not None:
            return loaded
        try:
            if self.neg_cache_path.is_file():
                neg = self.torch.load(str(self.neg_cache_path), map_location="cpu", weights_only=True)
                if isinstance(neg, dict) and neg.get("negative_prompt_embeds") is not None:
                    out = list(loaded)
                    out[neg_i] = neg["negative_prompt_embeds"]
                    if len(out) == 4:
                        if neg.get("negative_prompt_attention_mask") is None:
                            return None
                        out[3] = neg["negative_prompt_attention_mask"]
                    self.neg_hit = True
                    return tuple(out)
        except Exception as _exc:
            _quiet(_exc, "_detect_skippable_text_encoders")
        return None

    def install(self):
        orig_encode = getattr(self.pipe, "encode_prompt", None)
        if orig_encode is None:
            return False
        raw_fn = orig_encode
        while hasattr(raw_fn, "__wrapped__"):
            raw_fn = raw_fn.__wrapped__
        try:
            orig_params = set(inspect.signature(raw_fn).parameters)
        except Exception:
            orig_params = set()
        cache = self

        def cached_encode(*a, **kw):
            target_dev = kw.get("device") or getattr(cache.pipe, "_execution_device", None) or cache.default_device
            asked = kw.get("prompt", a[0] if a else None)
            if isinstance(asked, str) and asked != cache.prompt_full:
                return orig_encode(*a, **kw)  # a different prompt (long clips: one per chunk) is never served from this cache
            if cache.cache_path.is_file():
                try:
                    loaded = cache.torch.load(str(cache.cache_path), map_location="cpu", weights_only=True)
                    loaded = cache._with_negative(loaded, kw)
                    if loaded is None:
                        raise LookupError("cached prompt has no negative embeds and this call needs them")
                    cache.hit = True
                    _update_prompt_index(
                        cache.cache_dir,
                        cache.key,
                        {
                            "prompt_preview": cache.prompt_preview,
                            "model": str(cache.model_ref),
                            "bytes": cache.cache_path.stat().st_size,
                            "hit_inc": 1,
                        },
                    )
                    return _unpack_tensors_device(loaded, target_dev, cache.torch)
                except Exception as _exc:
                    _quiet(_exc, "_detect_skippable_text_encoders")

            injected_keys = []
            if (
                "negative_prompt_embeds" in orig_params
                and kw.get("negative_prompt_embeds") is None
                and cache.neg_cache_path.is_file()
            ):
                try:
                    neg_payload = cache.torch.load(str(cache.neg_cache_path), map_location="cpu", weights_only=True)
                    if isinstance(neg_payload, dict) and neg_payload and all(
                        k in orig_params and kw.get(k) is None for k in neg_payload
                    ):
                        for k, v in neg_payload.items():
                            kw[k] = _unpack_tensors_device(v, target_dev, cache.torch)
                            injected_keys.append(k)
                        cache.neg_hit = True
                except Exception:
                    for k in injected_keys:
                        kw.pop(k, None)
                    injected_keys.clear()

            try:
                out = orig_encode(*a, **kw)
            except Exception:
                if injected_keys:
                    for k in injected_keys:
                        kw.pop(k, None)
                    cache.neg_hit = False
                    out = orig_encode(*a, **kw)
                else:
                    raise

            try:
                cache.cache_dir.mkdir(parents=True, exist_ok=True)
                packed = _pack_tensors_cpu(out, cache.torch)
                cache.torch.save(packed, str(cache.cache_path))
                cache.saved = True
                _update_prompt_index(
                    cache.cache_dir,
                    cache.key,
                    {
                        "prompt_preview": cache.prompt_preview,
                        "model": str(cache.model_ref),
                        "bytes": cache.cache_path.stat().st_size,
                        "hit_inc": 0,
                    },
                )
                if not cache.neg_cache_path.is_file() and isinstance(packed, tuple):
                    neg_payload = None
                    if len(packed) == 2 and packed[1] is not None:
                        neg_payload = {"negative_prompt_embeds": packed[1]}
                    elif (
                        len(packed) == 4
                        and packed[2] is not None
                        and packed[3] is not None
                        and "negative_prompt_attention_mask" in orig_params
                    ):
                        neg_payload = {
                            "negative_prompt_embeds": packed[2],
                            "negative_prompt_attention_mask": packed[3],
                        }
                    if neg_payload is not None:
                        cache.torch.save(neg_payload, str(cache.neg_cache_path))
            except Exception as _exc:
                _quiet(_exc, "_detect_skippable_text_encoders")
            return out

        cached_encode.__wrapped__ = raw_fn
        self.pipe.encode_prompt = cached_encode
        return True

    def stats(self):
        return {
            "enabled": True,
            "hit": self.hit,
            "neg_hit": self.neg_hit,
            "saved": self.saved,
            "key_prefix": self.key[:12],
        }


def apply_fp16_storage(pipe, args, hw, dtype, torch_mod):
    """Keep denoiser weights in fp16 but compute each layer in fp32 (diffusers layerwise casting).

    For GPUs whose fp16 math is slow (Maxwell, consumer Pascal) Ecto computes in fp32, which
    doubles weight memory. fp16 storage halves it again, so a 4-8 GB card can hold the denoiser.
    auto = on for CUDA runs that compute in fp32; fp16 = force on; off = disable.
    """
    mode = getattr(args, "storage_dtype", "auto")
    if mode == "off" or dtype != torch_mod.float32:
        return None
    if mode == "auto" and hw.get("device") != "cuda":
        return None
    applied = []
    for attr in DENOISER_ATTRS:
        mod = getattr(pipe, attr, None)
        if mod is None or not hasattr(mod, "enable_layerwise_casting"):
            continue
        mod.enable_layerwise_casting(storage_dtype=torch_mod.float16, compute_dtype=torch_mod.float32)
        # Pipelines take their latent dtype from module.dtype (now fp16); feed fp32 into fp32 compute.
        orig_forward = mod.forward

        def fp32_inputs(*a, _orig=orig_forward, **kw):
            cast = lambda t: t.float() if hasattr(t, "is_floating_point") and t.is_floating_point() else t
            return _orig(*[_map_tensors(x, cast) for x in a], **{k: _map_tensors(v, cast) for k, v in kw.items()})

        mod.forward = fp32_inputs
        applied.append(attr)
    if applied:
        log(f"fp16 weight storage + fp32 compute on {', '.join(applied)} (halves weight VRAM on fp32 GPUs).")
        return "fp16-storage/fp32-compute"
    return None
