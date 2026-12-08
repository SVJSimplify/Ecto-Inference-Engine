#!/usr/bin/env bash
# Checks the time-to-quality plan on a Kaggle 2x T4: GPU-to-GPU swap modes, Sharpen (re-decode saved
# latents), and the prompt encoder staying unloaded for a cached prompt with a LoRA preset.
# Usage (Kaggle cell):  !bash ~/.ecto/repo/bench/t4_plan.sh        (about 10 minutes)
set -u
OUT="${OUT:-/kaggle/working}"; mkdir -p "$OUT" && cd "$OUT" || exit 1
rm -f t6_*
export PYTHONUNBUFFERED=1
R="$HOME/.ecto/repo/crates/ecto/src/engine/video_runner.py"
[ -f "$R" ] || { echo "Ecto is not installed: run install.sh first"; exit 1; }
M=Wan-AI/Wan2.1-T2V-1.3B-Diffusers
PROMPT="A Beautiful Sunset At The Beach, Warm Gradients, Cinematic And Beautiful Scenery"
BASE=(--model "$M" --prompt "$PROMPT" --seconds 2 --size 480p --seed 42)
KEEP="Two-GPU|warmed|Latents saved|Sharpened|Skipping|text encoder|Step times|Done in|FAILED|Error|Traceback"
run() {
  local name="$1"; shift
  echo; echo "===== $name ($(date +%T))"
  timeout 1500 python -u "$R" "$@" > "t6_$name.log" 2>&1
  echo "exit $?"; grep -E "$KEEP" "t6_$name.log" | grep -v ECTO_METRICS | tail -6
}
peak() { grep -o '"peak_vram_per_gpu_mb": \[[^]]*\]' "t6_$1.log" | head -1; }

# 1. GPU-to-GPU swap modes (FastWan, tiny decoder). pinned is the new default.
ECTO_SEQ_SWAP=safe   run safe   "${BASE[@]}" --preset fastwan --mode max --vae tiny --output t6_safe.mp4
ECTO_SEQ_SWAP=pinned run pinned "${BASE[@]}" --preset fastwan --mode max --vae tiny --output t6_pinned.mp4 --save-latents
ECTO_SEQ_SWAP=p2p    run p2p    "${BASE[@]}" --preset fastwan --mode max --vae tiny --output t6_p2p.mp4

# 2. Sharpen the pinned preview with LightVAE and with the full VAE; render the same seed with the full VAE directly.
run sharp_light --decode-latents t6_pinned.latents.pt --vae light --output t6_sharp_light.mp4
run sharp_full  --decode-latents t6_pinned.latents.pt --vae full  --output t6_sharp_full.mp4
run direct_full "${BASE[@]}" --preset fastwan --mode max --vae full --output t6_direct_full.mp4

# 3. Lightning (a LoRA preset) on a cached prompt should no longer load the 6 GB prompt encoder.
run light "${BASE[@]}" --preset lightning --mode max --vae tiny --output t6_light.mp4

echo; echo "===== SUMMARY"
for n in safe pinned p2p direct_full light; do
  printf "%-12s %-20s %-34s %s\n" "$n" "$(grep -o 'Done in [0-9.]*s' "t6_$n.log" | head -1)" \
    "$(grep -o 'Step times (s): [0-9., ]*' "t6_$n.log" | head -1)" "$(peak "$n")"
done
for n in sharp_light sharp_full; do
  printf "%-12s %s\n" "$n" "$(grep -o 'in [0-9.]*s ->' "t6_$n.log" | head -1)"
done
grep -q '"text_encoder": "int8"' t6_light.log && echo "light: prompt encoder WAS loaded (not fixed)" || echo "light: prompt encoder skipped"
echo "===== same picture? (PSNR; 40+ dB = same, inf = identical)"
cmp() { printf "%-28s %s\n" "$1 vs $2" "$(ffmpeg -i "t6_$1.mp4" -i "t6_$2.mp4" -lavfi psnr -f null - 2>&1 | grep -o 'average:[0-9.inf]*' || echo missing)"; }
cmp safe pinned; cmp safe p2p; cmp sharp_full direct_full; cmp sharp_light direct_full
exit 0
