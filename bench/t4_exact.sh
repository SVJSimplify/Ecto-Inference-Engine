#!/usr/bin/env bash
# Exact speed-ups not yet measured on a Kaggle 2x T4: where a step's time goes (profile), FlashAttention-2
# for Turing, torch.compile, int8 matmuls (w8a8) and two-GPU attention. FastWan + tiny VAE, seed 42.
# Usage (Kaggle cell):  !bash ~/.ecto/repo/bench/t4_exact.sh        (about 30-45 min, most of it compiling)
set -u
OUT="${OUT:-/kaggle/working}"; mkdir -p "$OUT" && cd "$OUT" || exit 1
rm -f t5_*.log
export PYTHONUNBUFFERED=1
REPO="$HOME/.ecto/repo"; R="$REPO/crates/ecto/src/engine/video_runner.py"
[ -f "$R" ] || { echo "Ecto is not installed: run install.sh first"; exit 1; }
PROMPT="A Beautiful Sunset At The Beach, Warm Gradients, Cinematic And Beautiful Scenery"
BASE=(--model Wan-AI/Wan2.1-T2V-1.3B-Diffusers --prompt "$PROMPT" --seconds 2 --size 480p --seed 42 --vae tiny)
KEEP="Attention|attention|w8a8|compile|Two-GPU|two-GPU|GPU time|matmul|copy|other|Step times|Done in|FAILED|Error|Traceback"
run() {
  local name="$1"; shift
  echo; echo "===== $name ($(date +%T))"
  timeout 1800 python -u "$R" "${BASE[@]}" "$@" --output "t5_$name.mp4" > "t5_$name.log" 2>&1
  echo "exit $?"; grep -E "$KEEP" "t5_$name.log" | grep -v ECTO_METRICS | tail -8
}

echo "===== building flash-attention-turing (several minutes)"
timeout 2400 bash "$REPO/bench/install_fa_turing.sh" 2>&1 | tail -4 || echo "fa-turing build failed: its runs fall back to SDPA"

# Where the time goes: plain model, 7 steps without guidance (same per-step work as FastWan), profiled.
run profile --steps 7 --guidance-scale 1.0 --cache off --mode balanced --attn sdpa --profile
run base    --preset fastwan --mode balanced --attn sdpa
run fa      --preset fastwan --mode balanced --attn fa-turing
run compile --preset fastwan --mode balanced --attn sdpa --compile default
run w8a8    --preset fastwan --mode balanced --attn sdpa --quantize w8a8
run gpu2    --preset fastwan --mode max      --attn sdpa
run gpu2fa  --preset fastwan --mode max      --attn fa-turing

echo; echo "===== SUMMARY (FastWan, 3 steps; compile's first step includes one-off compiling)"
for n in base fa compile w8a8 gpu2 gpu2fa; do
  printf "%-8s %-22s %s\n" "$n" "$(grep -o 'Done in [0-9.]*s' "t5_$n.log" 2>/dev/null | head -1)" "$(grep -o 'Step times (s): .*' "t5_$n.log" 2>/dev/null | head -1)"
done
echo "===== same picture as base? (PSNR; 40+ dB = same, inf = identical)"
for n in fa compile w8a8 gpu2 gpu2fa; do
  if [ -f t5_base.mp4 ] && [ -f "t5_$n.mp4" ]; then
    printf "%-8s %s\n" "$n" "$(ffmpeg -i t5_base.mp4 -i "t5_$n.mp4" -lavfi psnr -f null - 2>&1 | grep -o 'average:[0-9.inf]*' || echo '?')"
  else printf "%-8s missing video\n" "$n"; fi
done
exit 0
