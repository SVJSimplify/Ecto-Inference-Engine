#!/usr/bin/env bash
# Two-GPU attention test on a Kaggle 2x T4: one GPU vs both, lightning and FastWan, tiny VAE.
# Usage (Kaggle cell):  !cd ~/.ecto/repo && git pull -q && bash bench/t4_twogpu.sh
set -u
OUT="${OUT:-/kaggle/working}"; mkdir -p "$OUT" && cd "$OUT" || exit 1
rm -f t4_*.log
export PYTHONUNBUFFERED=1
R="$HOME/.ecto/repo/crates/ecto/src/engine/video_runner.py"
[ -f "$R" ] || { echo "Ecto is not installed: run install.sh first"; exit 1; }
PROMPT="A Beautiful Sunset At The Beach, Warm Gradients, Cinematic And Beautiful Scenery"
run() {
  local name="$1"; shift
  echo; echo "===== $name ($(date +%T))"
  timeout 1200 python -u "$R" --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers --prompt "$PROMPT" --seconds 2 --size 480p \
    --seed 42 --vae tiny --attn sdpa "$@" --output "t4_$name.mp4" > "t4_$name.log" 2>&1
  echo "exit $?"; grep -E "two-GPU|Two-GPU|sequence|Step times|Done in|FAILED|Error|Traceback" "t4_$name.log" | tail -5
}
run light1 --preset lightning --mode balanced
run light2 --preset lightning --mode max
run fast1  --preset fastwan   --mode balanced
run fast2  --preset fastwan   --mode max
echo; echo "===== SUMMARY"
for n in light1 light2 fast1 fast2; do printf "%-7s %s\n" "$n" "$(grep -o 'Done in [0-9.]*s' "t4_$n.log" 2>/dev/null | head -1 || true)"; done
echo "===== same picture? (PSNR one GPU vs two; 40+ dB = same)"
for p in light fast; do printf "%-6s %s\n" "$p" "$(ffmpeg -i t4_${p}1.mp4 -i t4_${p}2.mp4 -lavfi psnr -f null - 2>&1 | grep -o 'average:[0-9.inf]*' || echo missing)"; done
exit 0
