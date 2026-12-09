#!/usr/bin/env bash
# One cell for Ecto Studio on Kaggle, in a fresh session or a running one. Installs Ecto when this session
# doesn't have it yet (Kaggle wipes it on restart), otherwise updates it, then starts bench/kaggle_studio.sh.
#   !curl -fsSL https://raw.githubusercontent.com/SVJSimplify/Ecto-Inference-Engine/main/bench/kaggle_go.sh | ECTO_LINK=<code> bash
# Leave out ECTO_LINK=<code> when the code is in a Kaggle Secret named ECTO_LINK.
# Everything is inside main(): bash reads the whole script before running it, so nothing below can eat it from stdin.
main() {
  set -uo pipefail
  export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
  local repo="$HOME/.ecto/repo" raw="https://raw.githubusercontent.com/SVJSimplify/Ecto-Inference-Engine/main"
  if [ ! -d "$repo/.git" ] || ! command -v cargo >/dev/null 2>&1 || ! command -v ecto >/dev/null 2>&1; then
    echo "New Kaggle session: installing Ecto (about 5 minutes, once per session)..."
    local inst; inst=$(mktemp)
    curl -fsSL "$raw/install.sh" -o "$inst" || { echo "Couldn't download the installer. Is Internet on in the notebook settings?"; exit 1; }
    bash "$inst" </dev/null || { echo "Install failed (see above)."; exit 1; }
    rm -f "$inst"
  elif ! { git -C "$repo" fetch -q --depth 1 origin main && git -C "$repo" reset -q --hard FETCH_HEAD; }; then
    echo "Could not update Ecto; using the copy already here."
  fi
  [ -f "$repo/bench/kaggle_studio.sh" ] || { echo "Ecto isn't installed in $repo. Run this cell again."; exit 1; }
  exec bash "$repo/bench/kaggle_studio.sh"
}
main "$@"
