"""The model catalog (models.json): licence, memory and speedup rules, checked before any weights download."""

# ruff: noqa: F401, E402

import json
import os
import time
from pathlib import Path

from .base import ecto_home, log

_CATALOG = None


def load_catalog() -> list:
    global _CATALOG
    if _CATALOG is None:
        path = Path(__file__).resolve().parent / "models.json"
        try:
            _CATALOG = json.loads(path.read_text(encoding="utf-8")).get("models", [])
        except (OSError, ValueError) as exc:
            log(f"Model catalog unreadable ({exc}); skipping licence and memory checks.")
            _CATALOG = []
    return _CATALOG


def catalog_entry(model_ref: str):
    """The catalog entry for a repo id or alias (case-insensitive), else None (local paths, unknown repos)."""
    key = str(model_ref or "").strip().lower()
    for entry in load_catalog():
        if key == entry["repo"].lower() or key in (a.lower() for a in entry.get("aliases", ())):
            return entry
    return None


def _licence_file() -> Path:
    return Path(ecto_home()) / "licences.json"


def _accepted() -> dict:
    try:
        return json.loads(_licence_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def check_licence(entry, accept: bool):
    lic = entry.get("licence") or {}
    if not lic.get("accept"):
        return
    repo = entry["repo"]
    done = _accepted()
    if done.get(repo) == lic["id"]:
        return
    if not accept:
        raise SystemExit(
            f"[ecto video] {repo} uses the {lic['id']} licence, which you need to read and accept first"
            f"{': ' + lic['url'] if lic.get('url') else ''}. Run again with --accept-licence once you have."
        )
    done[repo] = lic["id"]
    path = _licence_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(done, indent=2), encoding="utf-8")
    log(f"Recorded that you accepted the {lic['id']} licence for {repo} ({time.strftime('%Y-%m-%d')}).")


def check_memory(entry, hw):
    if hw.get("device") != "cuda" or os.environ.get("ECTO_SKIP_VRAM_CHECK") == "1":
        return
    need = float(entry.get("min_vram_gb") or 0)
    have = float(hw.get("total_vram_gb") or 0)
    if have and need > have + 0.5:
        smaller = [e["aliases"][0] for e in load_catalog() if e.get("runnable") and float(e.get("min_vram_gb") or 0) <= have]
        raise SystemExit(
            f"[ecto video] {entry['repo']} needs about {need:g} GB of GPU memory, and this GPU ({hw.get('name')}) has "
            f"{have:g} GB, so it would fail partway through the download or the run. "
            f"Models that fit: {', '.join(smaller) or 'none in the catalog'}. "
            "Set ECTO_SKIP_VRAM_CHECK=1 to try anyway."
        )


PLAIN_SETTINGS = {
    "cache": "off",
    "compile": "off",
    "attn": "sdpa",
    "kv_cache": "off",
    "rope_cache": "off",
    "schedule_cache": "off",
    "parallel_mode": "single",
    "prompt_cache": "off",
}


def apply_plain(args):
    """Stock Diffusers path for families whose Ecto speedups aren't checked yet."""
    if os.environ.get("ECTO_EXPERIMENTAL_SPEEDUPS") == "1":
        log("ECTO_EXPERIMENTAL_SPEEDUPS=1: keeping speedups on an unchecked model family.")
        return
    for name, value in PLAIN_SETTINGS.items():
        if hasattr(args, name):
            setattr(args, name, value)
    log("This model family's speedups aren't checked yet, so it runs on the plain Diffusers path.")


def apply_catalog(args, hw):
    """Run before loading: refuse what can't work here, apply the family's speedup rule."""
    entry = catalog_entry(getattr(args, "model", ""))
    if entry is None:
        return None
    if not entry.get("runnable", True):
        raise SystemExit(f"[ecto video] {entry['repo']} isn't supported by Ecto yet. {entry.get('note', '')}".rstrip())
    check_licence(entry, bool(getattr(args, "accept_licence", False)))
    check_memory(entry, hw)
    if entry.get("speedups") == "plain":
        apply_plain(args)
    return entry
