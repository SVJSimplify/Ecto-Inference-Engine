#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${ECTO_REPO_URL:-https://github.com/SVJSimplify/Ecto-Inference-Engine}"

if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
fi
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

if command -v apt-get >/dev/null 2>&1; then
  SUDO=""
  [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1 && SUDO="sudo"
  $SUDO apt-get update -qq || true
  $SUDO apt-get install -y -qq libvulkan1 mesa-vulkan-drivers pkg-config build-essential git ffmpeg || true
  if command -v nvidia-smi >/dev/null 2>&1 && [ ! -f /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
    $SUDO mkdir -p /usr/share/vulkan/icd.d || true
    printf '{\n  "file_format_version": "1.0.0",\n  "ICD": {\n    "library_path": "libGLX_nvidia.so.0",\n    "api_version": "1.3"\n  }\n}\n' | $SUDO tee /usr/share/vulkan/icd.d/nvidia_icd.json >/dev/null || true
  fi
fi

if [ -f "Cargo.toml" ] && grep -q 'name = "ecto"' Cargo.toml 2>/dev/null; then
  cargo install --path . --force
else
  cargo install --git "$REPO_URL" --force
fi

ECTO_BIN="$(command -v ecto || echo "$HOME/.cargo/bin/ecto")"
if [ -x "$ECTO_BIN" ]; then
  mkdir -p "$HOME/.local/bin"
  cp -f "$ECTO_BIN" "$HOME/.local/bin/ecto" 2>/dev/null || true
  if [ -w "/usr/local/bin" ]; then
    ln -sf "$ECTO_BIN" "/usr/local/bin/ecto" 2>/dev/null || cp -f "$ECTO_BIN" "/usr/local/bin/ecto"
  fi
fi

"$ECTO_BIN" scan || true
"$ECTO_BIN" bench --compare --gpu auto
