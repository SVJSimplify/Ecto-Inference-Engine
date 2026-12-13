"""Long clips (up to minutes) made chunk by chunk: per-chunk prompts, seam cross-fades and a colour drift guard.

Each chunk is a normal clip conditioned on the last frames of the one before (see pipeline's extend loop).
Everything here is plain numpy so it runs and is tested on CPU.
"""
from __future__ import annotations

import math
from pathlib import Path


def parse_chunk_prompts(spec: str, base_prompt: str, count: int) -> list[str]:
    """One prompt per chunk. spec is "a | b | c", one per line, or @file. Missing entries repeat the last;
    an empty entry means the base prompt."""
    spec = (spec or "").strip()
    if spec.startswith("@"):
        spec = Path(spec[1:]).expanduser().read_text(encoding="utf-8")
    parts = [p.strip() for p in (spec.splitlines() if "\n" in spec else spec.split("|"))] if spec else []
    out, last = [], base_prompt
    for i in range(count):
        if i < len(parts):
            last = parts[i] or base_prompt
        out.append(last)
    return out


def extra_chunks_for(seconds: float, frames: int, kept: int, fps: int) -> int:
    """Extend chunks needed after the first clip to reach `seconds` (each adds frames - kept new frames)."""
    if seconds <= 0 or fps <= 0:
        return 0
    need = int(round(seconds * fps)) - frames
    per = max(1, frames - max(0, kept))
    return max(0, math.ceil(need / per))


def chunk_kept_estimate(frames: int, image_only: bool) -> int:
    """Frames each extend chunk re-uses from the previous one: 1 for start-image models, (frames-1)//4 for VACE."""
    return 1 if image_only else max(1, (frames - 1) // 4)


class ChunkJoiner:
    """Joins chunks: cross-fades the re-rendered overlap and pulls each chunk's colours toward chunk 1."""

    def __init__(self, first_frames, np_mod, drift_guard: float = 0.5):
        self.np = np_mod
        self.frames = list(first_frames)
        self.strength = max(0.0, min(1.0, float(drift_guard)))
        self.ref = self._stats(self.frames)
        self.chunk_starts = [0]

    def _stats(self, frames):
        np = self.np
        sample = np.stack(frames[-min(len(frames), 8):]).astype(np.float32)
        return sample.reshape(-1, sample.shape[-1]).mean(0), sample.reshape(-1, sample.shape[-1]).std(0) + 1e-3

    def _match(self, frames):
        if self.strength <= 0 or not frames:
            return frames
        np = self.np
        mean, std = self._stats(frames)
        ref_mean, ref_std = self.ref
        # Partial mean/std transfer: keeps deliberate lighting changes, removes slow colour creep.
        gain = 1.0 + self.strength * (np.clip(ref_std / std, 0.8, 1.25) - 1.0)
        target = mean + self.strength * (ref_mean - mean)
        return [np.clip((f.astype(np.float32) - mean) * gain + target, 0, 255).round().astype(np.uint8) for f in frames]

    def tail(self, count: int):
        return self.frames[-max(1, count):]

    def add(self, new_frames, kept: int):
        """new_frames[:kept] re-render the conditioning tail; blend them in, then append the rest."""
        np = self.np
        new_frames = self._match(list(new_frames))
        kept = max(0, min(kept, len(new_frames), len(self.frames)))
        base = len(self.frames) - kept
        for i in range(kept):
            w = (i + 1) / (kept + 1)  # 0 -> 1 across the overlap
            old = self.frames[base + i].astype(np.float32)
            self.frames[base + i] = (old * (1 - w) + new_frames[i].astype(np.float32) * w).round().astype(np.uint8)
        self.chunk_starts.append(len(self.frames))
        self.frames.extend(new_frames[kept:])
        return len(new_frames) - kept

    def chunk(self, index: int):
        """Frames that chunk `index` added (for per-chunk previews)."""
        start = self.chunk_starts[index]
        end = self.chunk_starts[index + 1] if index + 1 < len(self.chunk_starts) else len(self.frames)
        return self.frames[start:end]
