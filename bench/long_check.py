#!/usr/bin/env python3
"""Kaggle 2x T4 check: the Wan 2.2 5B quality preset (1 and 2 GPUs) after the memory fix, then 30 s and 60 s
long clips with Wan 1.3B VACE (5 s chunks, each continuing the last).

Seam score = mean frame change at chunk joins / median frame change elsewhere (1.0 = join looks like any
other frame step). Drift = mean colour distance of each chunk from chunk 1 (0-255 scale).
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rivals", HERE / "rivals.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)

LONG = dict(w=832, h=480, frames=81, steps=8, cfg=1.0)
STORY = ["A red fox wakes up in fresh snow at dawn", "The fox trots through a pine forest",
         "The fox reaches a frozen river and sniffs the ice", "The fox leaps across the ice to the far bank"]


def seams(path, chunk_frames=81, kept=20):
    import imageio.v3 as iio
    import numpy as np
    fr = np.stack([f for f in iio.imread(path)]).astype(np.float32)
    d = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2, 3))
    joins = list(range(chunk_frames - 1, len(fr) - 1, chunk_frames - kept))
    other = np.delete(d, joins) if joins else d
    starts = [0] + [j + 1 for j in joins]
    means = [fr[s:e].mean(axis=(0, 1, 2)) for s, e in zip(starts, starts[1:] + [len(fr)])]
    drift = [round(float(np.abs(m - means[0]).mean()), 2) for m in means]
    return {"frames": len(fr), "chunks": len(starts),
            "seam_score": round(float(d[joins].mean() / max(1e-6, np.median(other))), 2) if joins else None,
            "drift_per_chunk": drift}


def main():
    R.OUT = Path("/kaggle/working/long_check")
    R.OUT.mkdir(parents=True, exist_ok=True)
    s5 = R.SUITES["wan22"]
    R.ecto("ecto_5b_quality_1gpu", "wan2.2-5b", s5, ["--mode", "balanced"])
    R.ecto("ecto_5b_quality_2gpu", "wan2.2-5b", s5, ["--mode", "max"], gpus="0,1")
    R.free_disk("Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    jobs = [("long_30s", ["--long", "30"]), ("long_60s_story", ["--long", "60", "--chunk-prompts", " | ".join(STORY)])]
    for key, runner in jobs:
        R.ecto(key, "wan-1.3b", LONG, ["--preset", "vace", "--mode", "balanced"], runner)
        row = R.RES["runs"].get(key, {})
        if row.get("ok"):
            try:
                row.update(seams(row["file"]))
            except Exception as exc:
                row["seam_error"] = f"{type(exc).__name__}: {exc}"[:300]
            R.record(key, **row)
    out = {"runs": {k: {x: v for x, v in r.items() if x not in ("cmd",)} for k, r in R.RES["runs"].items()},
           "errors": {k: v[-600:] for k, v in R.RES["errors"].items()}}
    (R.OUT / "long_check.json").write_text(json.dumps(out, indent=2))
    print("LONG_RESULTS " + json.dumps(out), flush=True)


if __name__ == "__main__":
    sys.exit(main())
