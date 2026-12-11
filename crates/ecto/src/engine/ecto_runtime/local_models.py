"""Finding, verifying and prefetching locally stored model weights."""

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
    GB,
    _quiet,
    ecto_home,
    log,
)

def _find_local_model_candidates(model_ref: str):
    """Collect candidate local directories/files on disk without triggering Hugging Face network calls."""
    cands = []
    p = Path(model_ref)
    if p.exists():
        cands.append(p)

    ecto_home = Path(os.environ.get("ECTO_HOME", str(Path.home() / ".ecto")))
    safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "--", model_ref.strip("/"))
    short_name = model_ref.split("/")[-1]
    for d in (ecto_home / "models" / short_name, ecto_home / "models" / safe_slug):
        if d.exists() and d not in cands:
            cands.append(d)

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        for d in (kaggle_input / short_name, kaggle_input / short_name.lower()):
            if d.exists() and d not in cands:
                cands.append(d)

    if "/" in model_ref and not model_ref.startswith(("http://", "https://")):
        hub_env = os.environ.get("HF_HUB_CACHE")
        if not hub_env and os.environ.get("HF_HOME"):
            hub_env = str(Path(os.environ["HF_HOME"]) / "hub")
        hub_dir = Path(hub_env) if hub_env else (Path.home() / ".cache" / "huggingface" / "hub")
        repo_cache = hub_dir / ("models--" + model_ref.strip("/").replace("/", "--"))
        if repo_cache.is_dir():
            ref_main = repo_cache / "refs" / "main"
            snaps_dir = repo_cache / "snapshots"
            if ref_main.is_file() and snaps_dir.is_dir():
                rev = ref_main.read_text(encoding="utf-8", errors="ignore").strip()
                if rev and (snaps_dir / rev).is_dir() and (snaps_dir / rev) not in cands:
                    cands.append(snaps_dir / rev)
            if snaps_dir.is_dir():
                for sd in sorted(snaps_dir.iterdir(), key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True):
                    if sd.is_dir() and sd not in cands:
                        cands.append(sd)
        try:
            from huggingface_hub import snapshot_download

            snap = Path(snapshot_download(repo_id=model_ref, local_files_only=True))
            if snap.exists() and snap not in cands:
                cands.append(snap)
        except Exception as _exc:
            _quiet(_exc, "_find_local_model_candidates")
    return cands


def _check_safetensors_header(path: Path) -> tuple[bool, str]:
    try:
        fsize = path.stat().st_size
        if fsize <= 16:
            return False, f"empty or truncated safetensors: {path.name}"
        with open(path, "rb") as fh:
            hdr_len = int.from_bytes(fh.read(8), "little")
            if hdr_len <= 0 or hdr_len > 100_000_000 or 8 + hdr_len > fsize:
                return False, f"corrupt safetensors header length: {path.name}"
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        if not isinstance(hdr, dict):
            return False, f"invalid safetensors header JSON: {path.name}"
        base = 8 + hdr_len
        for key, meta in hdr.items():
            if key == "__metadata__" or not isinstance(meta, dict):
                continue
            offsets = meta.get("data_offsets")
            if isinstance(offsets, (list, tuple)) and len(offsets) == 2:
                if base + int(offsets[1]) > fsize:
                    return False, f"truncated tensor payload in {path.name} ({key})"
        return True, "ok"
    except Exception as exc:
        return False, f"unreadable safetensors {path.name}: {exc}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_local_model_artifacts(model_path: Path, verify_hashes: bool = True) -> tuple[bool, str, dict]:
    """Verify local Diffusers/checkpoint completeness, safetensors headers, and SHA-256 hash integrity."""
    stats = {"artifacts": 0, "total_gb": 0.0, "reused_receipt": 0, "hashed_now": 0}
    if not model_path.exists():
        return False, "path does not exist", stats

    artifacts = []
    if model_path.is_file():
        if model_path.stat().st_size <= 0:
            return False, f"empty model file: {model_path.name}", stats
        if model_path.suffix.lower() == ".safetensors":
            ok, msg = _check_safetensors_header(model_path)
            if not ok:
                return False, msg, stats
        artifacts.append(model_path)
        root_dir = model_path.parent
    else:
        root_dir = model_path
        idx_path = model_path / "model_index.json"
        if idx_path.is_file():
            try:
                idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            except Exception as exc:
                return False, f"corrupt model_index.json: {exc}", stats
            artifacts.append(idx_path)
            for comp, spec_val in idx_data.items():
                if comp.startswith("_") or not isinstance(spec_val, list) or not spec_val or spec_val[0] is None:
                    continue
                sub_dir = model_path / comp
                if not sub_dir.is_dir():
                    return False, f"missing pipeline component directory: {comp}", stats
                index_files = sorted(list(sub_dir.glob("*.safetensors.index.json")) + list(sub_dir.glob("*.bin.index.json")))
                if index_files:
                    for idxf in index_files:
                        artifacts.append(idxf)
                        try:
                            wmap = json.loads(idxf.read_text(encoding="utf-8")).get("weight_map") or {}
                        except Exception as exc:
                            return False, f"corrupt shard index {comp}/{idxf.name}: {exc}", stats
                        for shard_name in sorted(set(wmap.values())):
                            shard_p = sub_dir / shard_name
                            if not shard_p.is_file() or shard_p.stat().st_size <= 0:
                                return False, f"missing/empty shard: {comp}/{shard_name}", stats
                            artifacts.append(shard_p)
                else:
                    weight_files = sorted(
                        list(sub_dir.glob("*.safetensors")) + list(sub_dir.glob("*.bin")) + list(sub_dir.glob("*.pt"))
                    )
                    if weight_files:
                        artifacts.extend(weight_files)
                    elif comp not in ("scheduler", "tokenizer", "tokenizer_2", "tokenizer_3", "feature_extractor", "image_processor"):
                        return False, f"missing weight files in component: {comp}", stats
                for cfg_name in ("config.json", "tokenizer_config.json", "scheduler_config.json"):
                    cp = sub_dir / cfg_name
                    if cp.is_file():
                        artifacts.append(cp)
        else:
            weight_files = sorted(list(model_path.glob("*.safetensors")) + list(model_path.glob("*.bin")))
            if not weight_files:
                return False, "missing model_index.json and weight files", stats
            artifacts.extend(weight_files)
            if (model_path / "config.json").is_file():
                artifacts.append(model_path / "config.json")

    dedup = []
    seen = set()
    for art in artifacts:
        key_str = str(art)
        if key_str not in seen:
            seen.add(key_str)
            dedup.append(art)
    artifacts = dedup

    total_bytes = 0
    for art in artifacts:
        if not art.is_file() or art.stat().st_size <= 0:
            return False, f"missing/empty artifact: {art.name}", stats
        total_bytes += art.stat().st_size
        if art.suffix.lower() == ".safetensors":
            ok, msg = _check_safetensors_header(art)
            if not ok:
                return False, msg, stats

    stats["artifacts"] = len(artifacts)
    stats["total_gb"] = round(total_bytes / (1024 ** 3), 2)
    if not verify_hashes:
        return True, f"verified {len(artifacts)} artifacts ({stats['total_gb']:.2f} GB, structural)", stats

    ecto_home = Path(os.environ.get("ECTO_HOME", str(Path.home() / ".ecto")))
    integrity_dir = ecto_home / "integrity"
    snap_id = hashlib.sha256(str(model_path.resolve()).encode("utf-8")).hexdigest()[:16]
    receipt_path = integrity_dir / f"{snap_id}.json"
    receipt = {}
    if receipt_path.is_file():
        try:
            loaded = json.loads(receipt_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                receipt = loaded
        except Exception:
            receipt = {}

    updated_receipt = {}
    for art in artifacts:
        try:
            rel = str(art.relative_to(root_dir))
        except Exception:
            rel = art.name
        st = art.stat()
        expected_blob_sha256 = None
        if art.is_symlink():
            try:
                resolved = art.resolve()
                if resolved.parent.name == "blobs" and re.fullmatch(r"[0-9a-f]{64}", resolved.name):
                    expected_blob_sha256 = resolved.name
            except Exception:
                expected_blob_sha256 = None

        rec = receipt.get(rel)
        if (
            isinstance(rec, dict)
            and rec.get("size") == st.st_size
            and rec.get("mtime_ns") == st.st_mtime_ns
            and isinstance(rec.get("sha256"), str)
        ):
            if expected_blob_sha256 is not None and rec["sha256"] != expected_blob_sha256:
                return False, f"hash mismatch vs HF blob for {rel}", stats
            updated_receipt[rel] = rec
            stats["reused_receipt"] += 1
            continue

        actual_sha256 = _sha256_file(art)
        stats["hashed_now"] += 1
        if expected_blob_sha256 is not None and actual_sha256 != expected_blob_sha256:
            return False, f"sha256 mismatch on {rel} (got {actual_sha256[:12]}, expected {expected_blob_sha256[:12]})", stats
        updated_receipt[rel] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": actual_sha256}

    try:
        integrity_dir.mkdir(parents=True, exist_ok=True)
        tmp_rec = integrity_dir / f".{snap_id}.{os.getpid()}.tmp"
        tmp_rec.write_text(json.dumps(updated_receipt, sort_keys=True), encoding="utf-8")
        os.replace(tmp_rec, receipt_path)
    except Exception as _exc:
        _quiet(_exc, "verify_local_model_artifacts")

    mode_tag = "receipt-cached" if stats["hashed_now"] == 0 else f"sha256-verified {stats['hashed_now']} file(s)"
    return True, f"verified {len(artifacts)} artifacts ({stats['total_gb']:.2f} GB, {mode_tag})", stats


def _resolve_local_model_dir(model_ref: str, local_only: bool = False, verify_hashes: bool = False) -> tuple[str, bool]:
    """Resolve model_ref to an existing verified local folder/file without network hits whenever already cached."""
    p = Path(model_ref)
    if p.exists():
        return str(p), True

    for cand in _find_local_model_candidates(model_ref):
        ok, _reason, _stats = verify_local_model_artifacts(cand, verify_hashes=verify_hashes)
        if ok:
            return str(cand), True

    if local_only:
        raise FileNotFoundError(
            f"Verified local cached snapshot not found for '{model_ref}'. Run once without --local-files-only to download."
        )
    return model_ref, False


def _available_system_ram_gb() -> float:
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except Exception as _exc:
        _quiet(_exc, "_available_system_ram_gb")
    return 0.0


def _model_disk_gb(model_ref: str) -> float:
    """On-disk size of the weights a run loads (0 if the model isn't downloaded yet)."""
    try:
        root, is_local = _resolve_local_model_dir(model_ref, local_only=True)
    except Exception:
        return 0.0
    root = Path(root)
    if not is_local or not root.is_dir():
        return 0.0
    total = 0
    for sub in root.iterdir():
        if sub.is_dir():
            total += sum(f.stat().st_size for f in sub.iterdir() if f.is_file() and f.suffix.lower() in (".safetensors", ".bin"))
    return total / GB


def _analyze_and_prefetch_model_shards(model_dir: str, skip_attrs=None, fast_shards: bool = True):
    """Inspect component safetensors footprints and safely warm compact active shards into OS page cache."""
    root = Path(model_dir)
    if not root.is_dir():
        return {}
    skip_set = set(skip_attrs.keys()) if isinstance(skip_attrs, dict) else set()
    comp_gb = {}
    shard_paths = []
    avail_ram_gb = _available_system_ram_gb()
    warm_budget_gb = (avail_ram_gb * 0.35) if avail_ram_gb > 0 else 8.0
    warmed_gb = 0.0
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        files = [f for f in sub.iterdir() if f.is_file() and f.suffix.lower() in (".safetensors", ".bin")]
        if not files:
            continue
        total_b = sum(f.stat().st_size for f in files)
        sub_gb = round(total_b / GB, 2)
        comp_gb[sub.name] = sub_gb
        if sub.name not in skip_set:
            # Skip pre-reading giant >=8GB components (e.g. 21GB UMT5 text_encoder) on <=32GB RAM VMs so mmap loads directly without thrashing page cache.
            if sub_gb <= 8.0 and (warmed_gb + sub_gb) <= warm_budget_gb:
                shard_paths.extend(f for f in files if f.suffix.lower() == ".safetensors")
                warmed_gb += sub_gb

    if comp_gb:
        summary = ", ".join(
            f"{k}={v}GB{'(skipped)' if k in skip_set else ''}"
            for k, v in comp_gb.items()
        )
        log(f"Weight profile: {summary}")

    if fast_shards and shard_paths:
        log(f"Fast-warming {len(shard_paths)} active shard(s) ({warmed_gb:.2f} GB)...")
        def _warm_file(fp: Path):
            try:
                with fp.open("rb") as fh:
                    while fh.read(4 * 1024 * 1024):
                        pass
            except Exception as _exc:
                _quiet(_exc, "_analyze_and_prefetch_model_shards")

        with ThreadPoolExecutor(max_workers=min(4, len(shard_paths))) as pool:
            list(pool.map(_warm_file, shard_paths))
    return comp_gb
