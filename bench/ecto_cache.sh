#!/usr/bin/env bash
# Keep Ecto's caches between Kaggle sessions, so a new session starts warm instead of redoing work:
# compiled GPU kernels (cache/inductor), the int8 text encoder (cache/te_int8), step-skip calibrations,
# prompt embeddings (prompt_cache) and the measured hardware profile (profile.json).
#
#   bash bench/ecto_cache.sh export   copy them to /kaggle/working/ecto-cache (saved with the notebook's output)
#   bash bench/ecto_cache.sh import   copy them back from any input that holds an ecto-cache folder
#
# To reuse them: in the notebook, Add Input -> your own notebook's output (or a Dataset made from it).
# Model weights are not included: Hugging Face downloads on Kaggle are fast, and they would fill the 20 GB output.
set -uo pipefail
ECTO_HOME_DIR="${ECTO_HOME:-$HOME/.ecto}"
OUT="${ECTO_CACHE_EXPORT_DIR:-/kaggle/working/ecto-cache}"
ITEMS=(cache prompt_cache profile.json)

case "${1:-}" in
  export)
    [ -d "$(dirname "$OUT")" ] || { echo "ecto_cache: $(dirname "$OUT") not found (not on Kaggle?)"; exit 0; }
    mkdir -p "$OUT"
    for it in "${ITEMS[@]}"; do
      [ -e "$ECTO_HOME_DIR/$it" ] && cp -ru "$ECTO_HOME_DIR/$it" "$OUT/" 2>/dev/null
    done
    echo "ecto_cache: saved $(du -sh "$OUT" 2>/dev/null | cut -f1) to $OUT"
    ;;
  import)
    for d in /kaggle/input/*/ecto-cache /kaggle/input/*/*/ecto-cache /kaggle/input/*/*/*/ecto-cache; do
      [ -d "$d" ] || continue
      mkdir -p "$ECTO_HOME_DIR"
      cp -rn "$d"/. "$ECTO_HOME_DIR/" 2>/dev/null
      echo "ecto_cache: reusing caches from $d ($(du -sh "$d" 2>/dev/null | cut -f1))"
      exit 0
    done
    ;;
  *) echo "usage: bash bench/ecto_cache.sh export|import"; exit 2 ;;
esac
