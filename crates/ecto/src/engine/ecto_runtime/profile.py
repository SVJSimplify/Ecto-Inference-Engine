"""Phase 0: a per-model profile, so speedups adapt to each model's layout instead of assuming Wan.

The profile is read from the loaded pipeline (no GPU work): which denoisers it has, their repeated
blocks, how it runs guidance, its scheduler, decoder and text encoders. Speedups ask the profile
whether they apply, and the profile is written into the run's metrics so results say what ran.
"""

import inspect

from .base import DENOISER_ATTRS, TEXT_ENCODER_ATTRS, _map_tensors, _sample_parts, log

BLOCK_LIST_NAMES = ("blocks", "transformer_blocks", "single_transformer_blocks")


def _blocks(mod):
    for name in BLOCK_LIST_NAMES:
        cand = getattr(mod, name, None)
        if cand is not None and hasattr(cand, "__len__") and len(cand):
            return name, len(cand)
    return None, 0


def _call_src(pipe) -> str:
    try:
        return inspect.getsource(type(pipe).__call__)
    except (OSError, TypeError):
        return ""


def guidance_style(pipe) -> str:
    """How the pipeline runs classifier-free guidance.

    batched:    conditional and unconditional go through the denoiser as one batch of 2 (LTX-Video, CogVideoX).
    sequential: two denoiser calls per step (Wan).
    dynamic:    batched, and the pipeline rewrites its guidance scale every step (CogVideoX use_dynamic_cfg),
                so changing pipe._guidance_scale has no effect.
    none:       the pipeline takes no guidance scale.
    """
    params = inspect.signature(pipe.__call__).parameters
    if "guidance_scale" not in params:
        return "none"
    src = _call_src(pipe)
    if "use_dynamic_cfg" in params:
        return "dynamic"
    if "[latents] * 2" in src or "[latents]*2" in src or "latents] * 2" in src:
        return "batched"
    return "sequential"


def model_profile(pipe) -> dict:
    denoisers = {}
    for attr in DENOISER_ATTRS:
        mod = getattr(pipe, attr, None)
        if mod is None:
            continue
        name, n = _blocks(mod)
        denoisers[attr] = {"class": type(mod).__name__, "block_list": name, "blocks": n}
    vae = getattr(pipe, "vae", None)
    sched = getattr(pipe, "scheduler", None)
    return {
        "pipeline": type(pipe).__name__,
        "denoisers": denoisers,
        "experts": len(denoisers),
        "guidance": guidance_style(pipe),
        "scheduler": type(sched).__name__ if sched is not None else None,
        "vae": type(vae).__name__ if vae is not None else None,
        "text_encoders": [type(getattr(pipe, a)).__name__ for a in TEXT_ENCODER_ATTRS if getattr(pipe, a, None) is not None],
    }


def log_profile(prof: dict):
    dens = ", ".join(f"{k}={v['class']}({v['blocks']} blocks)" for k, v in prof["denoisers"].items()) or "none"
    log(f"Model profile: {prof['pipeline']} | {dens} | guidance {prof['guidance']} | {prof['scheduler']} | "
        f"decoder {prof['vae']} | text {', '.join(prof['text_encoders']) or 'none'}")


class CfgCutWrapper:
    """Guidance only for the first N steps, for any model.

    Sequential pipelines (Wan) stop guidance by setting pipe._guidance_scale = 1, which skips the second call.
    Batched pipelines can't: their prompt embeddings are already a batch of 2, so a batch-1 latent would no longer
    match, and CogVideoX's dynamic guidance overwrites the scale every step. Here, once cut, a batch-2 call runs
    only the conditional half and returns it twice; the pipeline's guidance formula then yields the conditional
    prediction (uncond + s * (cond - uncond) with uncond == cond), at half the denoiser cost.
    Diffusers orders the batch [uncond, cond].
    """

    def __init__(self, torch_mod, denoiser):
        self.torch = torch_mod
        self.denoiser = denoiser
        self.orig = denoiser.forward
        self.active = False
        self.halved_calls = 0

    def install(self):
        self.denoiser.forward = self

    def __call__(self, *args, **kwargs):
        hs = kwargs.get("hidden_states") if "hidden_states" in kwargs else (args[0] if args else None)
        if not self.active or args or hs is None or hs.shape[0] != 2:
            return self.orig(*args, **kwargs)
        half = _map_tensors(kwargs, lambda t: t[1:2] if t.ndim > 0 and t.shape[0] == 2 else t)
        out = self.orig(**half)
        s, rebuild = _sample_parts(out)
        self.halved_calls += 1
        return rebuild(self.torch.cat([s, s], dim=0))

    def stats(self):
        return {"halved_calls": self.halved_calls}
