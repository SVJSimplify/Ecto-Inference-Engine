#!/usr/bin/env bash
# Speed levers for the lightning preset on a Kaggle 2x T4: SageAttention 1, NAG cost, both GPUs.
# Usage (Kaggle cell):  !cd ~/.ecto/repo && git pull -q && bash bench/t4_speed.sh
# Writes t3_<name>.mp4 / .log into /kaggle/working (or $OUT) and prints a summary.
set -u
OUT="${OUT:-/kaggle/working}"
mkdir -p "$OUT" && cd "$OUT" || exit 1
rm -f t3_*.log
export PYTHONUNBUFFERED=1
R="$HOME/.ecto/repo/crates/ecto/src/engine/video_runner.py"
[ -f "$R" ] || { echo "Ecto is not installed: run install.sh first"; exit 1; }

echo "Installing SageAttention 1.0.6 (supports Turing / T4) ..."
pip install -q sageattention==1.0.6 2>&1 | tail -1
python -c "import sageattention, triton; print('sageattention ok | triton', triton.__version__)" || echo "sageattention import failed: the sage runs will fall back to SDPA"

PROMPT="A Beautiful Sunset At The Beach, Warm Gradients, Cinematic And Beautiful Scenery"
KEEP="Attention|sequence|split|Step times|Done in|FAILED|Error|Traceback"

run() {
  local name="$1"; shift
  echo
  echo "===== $name ($(date +%T))"
  timeout 1200 python -u "$R" --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers --prompt "$PROMPT" \
    --seconds 2 --size 480p --seed 42 --preset lightning "$@" --output "t3_$name.mp4" > "t3_$name.log" 2>&1
  echo "exit $?"
  grep -E "$KEEP" "t3_$name.log" | tail -6
}

run base    --mode balanced --vae tiny --attn sdpa
run sage    --mode balanced --vae tiny --attn sage
run nonag   --mode balanced --vae tiny --attn sdpa --nag off
run max     --mode max      --vae tiny --attn sdpa
run maxfull --mode max      --vae full --attn sdpa
run best    --mode max      --vae tiny --attn sage
run fwbest  --preset fastwan --mode max --vae tiny --attn sage
run fwfull  --preset fastwan --mode max --vae full --attn sage

echo
echo "===== SUMMARY: time per clip (excluding model load)"
for n in base sage nonag max maxfull best fwbest fwfull; do
  printf "%-8s %s\n" "$n" "$(grep -o 'Done in [0-9.]*s' "t3_$n.log" 2>/dev/null | head -1 || true)"
done
echo
echo "===== quality vs base (PSNR, higher = closer; 40+ dB looks the same)"
for n in sage nonag max best; do
  if [ -f "t3_base.mp4" ] && [ -f "t3_$n.mp4" ]; then
    printf "%-8s %s\n" "$n" "$(ffmpeg -i t3_base.mp4 -i "t3_$n.mp4" -lavfi psnr -f null - 2>&1 | grep -o 'average:[0-9.inf]*' || true)"
  else
    printf "%-8s missing video\n" "$n"
  fi
done
ls -la t3_*.mp4 2>/dev/null || true
exit 0
