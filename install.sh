#!/usr/bin/env bash
# Ecto All-In-One High-Speed Installer (Rust CLI + Vulkan + PyTorch Video Speed Stack)
# Works on Kaggle (GPU T4 x2 / P100), Google Colab, Ubuntu/Debian, macOS, and WSL2.
set -euo pipefail

# Key of the prebuilt binary that matches a checkout: a hash of every file the binary is built from.
# The CLI prebuilt workflow (.github/workflows/cli-prebuilt.yml) names its uploads with the same key.
binary_key() {
  git -C "$1" ls-tree -r HEAD -- Cargo.toml Cargo.lock crates studio/ui | sha256sum | cut -c1-16
}
if [ "${1:-}" = "--print-binary-key" ]; then
  binary_key .
  exit 0
fi

REPO_URL="${ECTO_REPO_URL:-https://github.com/SVJSimplify/Ecto-Inference-Engine}"
ECTO_HOME_DIR="${ECTO_HOME:-$HOME/.ecto}"
REPO_SRC_DIR="${ECTO_SRC_DIR:-$ECTO_HOME_DIR/repo}"
# Branch to install. Saved in ~/.ecto/branch so `ecto update` keeps following it.
# Test a branch:  curl -fsSL https://raw.githubusercontent.com/SVJSimplify/Ecto-Inference-Engine/BRANCH/install.sh | ECTO_BRANCH=BRANCH bash
# Back to main:   curl -fsSL https://raw.githubusercontent.com/SVJSimplify/Ecto-Inference-Engine/main/install.sh | ECTO_BRANCH=main bash
ECTO_BRANCH="${ECTO_BRANCH:-$(cat "$ECTO_HOME_DIR/branch" 2>/dev/null || echo main)}"
case "$ECTO_BRANCH" in
  ""|-*|*[!A-Za-z0-9._/-]*) echo "Invalid ECTO_BRANCH '$ECTO_BRANCH'"; exit 1 ;;
esac
mkdir -p "$ECTO_HOME_DIR"
printf '%s\n' "$ECTO_BRANCH" > "$ECTO_HOME_DIR/branch"
[ "${1:-}" = "--update-binary" ] || echo "Installing Ecto from branch: $ECTO_BRANCH"

[ "${1:-}" = "--update-binary" ] || echo "[1/5] Checking system GPU dependencies..."
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
# Rust is only installed when the binary has to be built (no prebuilt one matches this code).
ensure_rust() {
  if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y || { echo "      Warning: rustup install failed; continuing with the Python runtime."; return 1; }
  fi
  # A half-installed toolchain ("missing manifest", "error reading rustc version") makes every
  # cargo call fail. Detect it and reinstall stable instead of aborting the whole install.
  if command -v rustup >/dev/null 2>&1 && ! rustc --version >/dev/null 2>&1; then
    echo "      Rust toolchain looks broken; reinstalling stable..."
    rustup toolchain uninstall stable >/dev/null 2>&1 || rm -rf "$HOME/.rustup/toolchains/stable-"* || true
    rustup toolchain install stable --profile minimal || true
    rustup default stable >/dev/null 2>&1 || true
  fi
  command -v cargo >/dev/null 2>&1
}

# Download the prebuilt Linux binary for this exact code, if CI has published it. ECTO_PREBUILT=0 skips it.
try_prebuilt() {
  [ "${ECTO_PREBUILT:-1}" != "0" ] && [ "${ECTO_FORCE_REBUILD:-0}" != "1" ] || return 1
  [ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "x86_64" ] || return 1
  local key tag url tmp want got
  key="$(binary_key "$1" 2>/dev/null)" && [ -n "$key" ] || return 1
  tag="cli-prebuilt-${ECTO_BRANCH//\//-}"
  url="${REPO_URL%.git}/releases/download/$tag/ecto-linux-x86_64-$key"
  tmp="$(mktemp)"
  if curl -fsSL --retry 2 "$url" -o "$tmp" && want="$(curl -fsSL --retry 2 "$url.sha256")" \
     && got="$(sha256sum "$tmp" | cut -d' ' -f1)" && [ "$got" = "$want" ] && chmod +x "$tmp" && "$tmp" --help >/dev/null 2>&1; then
    mkdir -p "$HOME/.cargo/bin"
    mv -f "$tmp" "$HOME/.cargo/bin/ecto"
    echo "      Using the prebuilt ecto binary ($key); skipped installing Rust and compiling."
    return 0
  fi
  rm -f "$tmp"
  echo "      No prebuilt binary for this code yet; building from source (about 3 minutes)."
  return 1
}

# `install.sh --update-binary <checkout>`: bring the ecto binary up to date with a checkout (prebuilt when
# CI has one, otherwise built). Used by bench/kaggle_studio.sh after it pulls new code.
if [ "${1:-}" = "--update-binary" ]; then
  src="${2:-$REPO_SRC_DIR}"
  export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ECTO_HOME_DIR/target}"
  if try_prebuilt "$src" || { ensure_rust && cargo install -q --path "$src" --force; }; then
    git -C "$src" rev-parse HEAD > "$ECTO_HOME_DIR/last_rust_rev" 2>/dev/null || true
    [ -w /usr/local/bin ] && ln -sf "$HOME/.cargo/bin/ecto" /usr/local/bin/ecto
    exit 0
  fi
  exit 1
fi

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ECTO_HOME_DIR/target}"

if command -v apt-get >/dev/null 2>&1; then
  if [ "${ECTO_FORCE_APT:-0}" = "1" ] || ! command -v ffmpeg >/dev/null 2>&1 || ! command -v pkg-config >/dev/null 2>&1 || ! command -v cc >/dev/null 2>&1; then
    SUDO=""
    [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1 && SUDO="sudo"
    $SUDO apt-get update -qq || true
    $SUDO apt-get install -y -qq libvulkan1 mesa-vulkan-drivers pkg-config build-essential git ffmpeg python3-pip || true
  fi
  if command -v nvidia-smi >/dev/null 2>&1 && [ ! -f /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
    SUDO=""
    [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1 && SUDO="sudo"
    $SUDO mkdir -p /usr/share/vulkan/icd.d || true
    printf '{\n  "file_format_version": "1.0.0",\n  "ICD": {\n    "library_path": "libGLX_nvidia.so.0",\n    "api_version": "1.3"\n  }\n}\n' | $SUDO tee /usr/share/vulkan/icd.d/nvidia_icd.json >/dev/null || true
  fi
fi

echo "[2/5] Installing Python Wave 1+2+3 video speed stack (Diffusers, PEFT, hf_transfer, torchao/SageAttention)..."
PY_BIN=""
if command -v python3 >/dev/null 2>&1; then
  PY_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PY_BIN="python"
fi

pip_install() {
  if command -v uv >/dev/null 2>&1; then
    uv pip install --system -q "$@" 2>/dev/null || uv pip install -q "$@" && return 0
  fi
  "$PY_BIN" -m pip install -q --upgrade "$@" 2>/dev/null || "$PY_BIN" -m pip install -q --upgrade --break-system-packages "$@"
}

if [ -n "$PY_BIN" ]; then
  # Pre-Turing NVIDIA GPUs (Maxwell sm_5x, Pascal sm_6x, Volta sm_70) are not in current PyTorch
  # CUDA 12.8+/13 wheels. The CUDA 12.6 wheels (PyTorch <= 2.14) are the last that include them.
  LEGACY_CC=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    LEGACY_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
  fi
  case "$LEGACY_CC" in
    5.*|6.*|7.0)
      SM_TAG="sm_$(printf '%s' "$LEGACY_CC" | tr -d '.')"
      if ! "$PY_BIN" -c "import torch,sys; sys.exit(0 if '$SM_TAG' in torch.cuda.get_arch_list() else 1)" >/dev/null 2>&1; then
        echo "      Older GPU detected (compute $LEGACY_CC); installing PyTorch CUDA 12.6 build that still supports it..."
        pip_install --index-url https://download.pytorch.org/whl/cu126 "torch<2.15" || \
          echo "      Warning: could not install a PyTorch build for compute $LEGACY_CC; GPU may be unusable."
      fi
      ;;
  esac
  if [ "${ECTO_FORCE_PIP:-0}" = "1" ] || ! "$PY_BIN" -c "import torch, diffusers, transformers, accelerate, peft, imageio_ffmpeg" >/dev/null 2>&1; then
    if ! "$PY_BIN" -c "import torch" >/dev/null 2>&1; then
      pip_install torch || true
    fi
    pip_install diffusers transformers accelerate safetensors sentencepiece ftfy imageio imageio-ffmpeg pillow numpy peft hf_transfer scikit-image opencv-python-headless || true
    pip_install torchao || true
  else
    echo "      Python video stack already installed (set ECTO_FORCE_PIP=1 to upgrade)."
  fi
  # Small text-cleaning deps that preinstalled stacks (Kaggle, Colab) often lack; Wan prompts need ftfy.
  for mod in ftfy sentencepiece; do
    "$PY_BIN" -c "import $mod" >/dev/null 2>&1 || pip_install "$mod" || true
  done
  if [ "${ECTO_SKIP_SAGE:-0}" != "1" ] && command -v nvidia-smi >/dev/null 2>&1 && command -v nvcc >/dev/null 2>&1; then
    GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
    CC_MAJOR="${GPU_CC%%.*}"
    if [ "${ECTO_FORCE_SAGE:-0}" = "1" ] || { [ -n "$CC_MAJOR" ] && [ "$CC_MAJOR" -ge 8 ] 2>/dev/null; }; then
      echo "      Ampere+ CUDA GPU detected (sm_${GPU_CC}); installing optional SageAttention INT8 kernel..."
      pip_install --no-build-isolation sageattention || true
    else
      echo "      Skipping SageAttention on pre-Ampere GPU (compute_cap=${GPU_CC:-unknown}; CUDA SDPA is faster & stable)."
    fi
  fi
else
  echo "      Warning: python3 not found; Rust CLI will still install, install Python 3.10+ for video generation."
fi

echo "[3/5] Configuring Ecto caches, prompt-cache directory, and fast allocator environment..."
mkdir -p "$ECTO_HOME_DIR/prompt_cache" "$ECTO_HOME_DIR/models" "$ECTO_HOME_DIR/bench" "$ECTO_HOME_DIR/tests"
cat <<'__ECTO_ENV_EOF__' > "$ECTO_HOME_DIR/env.sh"
# Source this file if running Python scripts directly outside `ecto`
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export ECTO_PROMPT_CACHE_DIR="${ECTO_PROMPT_CACHE_DIR:-$HOME/.ecto/prompt_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export ECTO_GLOBAL_CACHE="${ECTO_GLOBAL_CACHE:-1}"
__ECTO_ENV_EOF__
# shellcheck source=/dev/null
. "$ECTO_HOME_DIR/env.sh" || true

echo "[4/5] Building & installing Ecto binary + benchmark suite..."
mkdir -p "$ECTO_HOME_DIR/src/engine"
if [ -f "Cargo.toml" ] && grep -q 'name = "ecto"' Cargo.toml 2>/dev/null; then
  NEW_REV="$(git rev-parse HEAD 2>/dev/null || true)"
  PREV_REV="$(cat "$ECTO_HOME_DIR/last_rust_rev" 2>/dev/null || true)"
  if [ "${ECTO_FORCE_REBUILD:-0}" = "1" ] || [ -z "$NEW_REV" ] || [ "$NEW_REV" != "$PREV_REV" ] || [ ! -x "$HOME/.cargo/bin/ecto" ]; then
    if try_prebuilt . || { ensure_rust && cargo install --path . --force; }; then
      [ -n "$NEW_REV" ] && printf '%s\n' "$NEW_REV" > "$ECTO_HOME_DIR/last_rust_rev" || true
    else
      echo "      Warning: Rust build failed; the Python runtime and benchmarks are still installed."
    fi
  else
    echo "      Ecto binary already up-to-date (rev ${NEW_REV:0:8}; skipping Cargo rebuild, set ECTO_FORCE_REBUILD=1 to force)."
  fi
  mkdir -p "$ECTO_HOME_DIR/bench" "$ECTO_HOME_DIR/tests" "$ECTO_HOME_DIR/src/engine"
  [ -f "bench/kaggle_t4_bench.py" ] && cp -f bench/kaggle_t4_bench.py "$ECTO_HOME_DIR/bench/" || true
  [ -f "bench/compare_engines.py" ] && cp -f bench/compare_engines.py "$ECTO_HOME_DIR/bench/" || true
  [ -f "tests/runner_smoke.py" ] && cp -f tests/runner_smoke.py "$ECTO_HOME_DIR/tests/" || true
  [ -f "crates/ecto/src/engine/video_runner.py" ] && cp -f crates/ecto/src/engine/video_runner.py "$ECTO_HOME_DIR/src/engine/video_runner.py" || true
  mkdir -p "$ECTO_HOME_DIR/src/engine/ecto_runtime"
  cp -f crates/ecto/src/engine/ecto_runtime/*.py crates/ecto/src/engine/ecto_runtime/models.json "$ECTO_HOME_DIR/src/engine/ecto_runtime/" 2>/dev/null || true
else
  if [ -d "$REPO_SRC_DIR/.git" ]; then
    if ! (git -C "$REPO_SRC_DIR" fetch --depth 1 origin "$ECTO_BRANCH" && git -C "$REPO_SRC_DIR" reset --hard FETCH_HEAD); then
      rm -rf "$REPO_SRC_DIR"
      git clone --depth 1 --branch "$ECTO_BRANCH" "$REPO_URL" "$REPO_SRC_DIR"
    fi
  else
    rm -rf "$REPO_SRC_DIR"
    git clone --depth 1 --branch "$ECTO_BRANCH" "$REPO_URL" "$REPO_SRC_DIR"
  fi
  NEW_REV="$(git -C "$REPO_SRC_DIR" rev-parse HEAD 2>/dev/null || true)"
  PREV_REV="$(cat "$ECTO_HOME_DIR/last_rust_rev" 2>/dev/null || true)"
  if [ "${ECTO_FORCE_REBUILD:-0}" = "1" ] || [ -z "$NEW_REV" ] || [ "$NEW_REV" != "$PREV_REV" ] || [ ! -x "$HOME/.cargo/bin/ecto" ]; then
    if try_prebuilt "$REPO_SRC_DIR" || { ensure_rust && cargo install --path "$REPO_SRC_DIR" --force; }; then
      [ -n "$NEW_REV" ] && printf '%s\n' "$NEW_REV" > "$ECTO_HOME_DIR/last_rust_rev" || true
    else
      echo "      Warning: Rust build failed; the Python runtime and benchmarks are still installed."
    fi
  else
    echo "      Ecto binary already up-to-date (rev ${NEW_REV:0:8}; skipping Cargo rebuild, set ECTO_FORCE_REBUILD=1 to force)."
  fi
  mkdir -p "$ECTO_HOME_DIR/bench" "$ECTO_HOME_DIR/tests" "$ECTO_HOME_DIR/src/engine"
  cp -f "$REPO_SRC_DIR"/bench/*.py "$ECTO_HOME_DIR/bench/" 2>/dev/null || true
  cp -f "$REPO_SRC_DIR"/tests/*.py "$ECTO_HOME_DIR/tests/" 2>/dev/null || true
  [ -f "$REPO_SRC_DIR/crates/ecto/src/engine/video_runner.py" ] && cp -f "$REPO_SRC_DIR/crates/ecto/src/engine/video_runner.py" "$ECTO_HOME_DIR/src/engine/video_runner.py" || true
  mkdir -p "$ECTO_HOME_DIR/src/engine/ecto_runtime"
  cp -f "$REPO_SRC_DIR"/crates/ecto/src/engine/ecto_runtime/*.py "$REPO_SRC_DIR"/crates/ecto/src/engine/ecto_runtime/models.json "$ECTO_HOME_DIR/src/engine/ecto_runtime/" 2>/dev/null || true
fi
rm -f "$ECTO_HOME_DIR/runtime/patch_video_runner.py"

ECTO_BIN="$HOME/.cargo/bin/ecto"
[ -x "$ECTO_BIN" ] || ECTO_BIN="$(command -v ecto || true)"
mkdir -p "$HOME/.local/bin"
if [ -x "$ECTO_BIN" ]; then
  if [ "$ECTO_BIN" != "$HOME/.local/bin/ecto" ]; then
    cp -f "$ECTO_BIN" "$HOME/.local/bin/ecto" 2>/dev/null || true
  fi
  if [ -w "/usr/local/bin" ]; then
    ln -sf "$ECTO_BIN" "/usr/local/bin/ecto" 2>/dev/null || cp -f "$ECTO_BIN" "/usr/local/bin/ecto"
  fi
fi

# Install 1-command benchmark & engine leaderboard helpers
if [ -f "$ECTO_HOME_DIR/bench/kaggle_t4_bench.py" ]; then
  cat <<'__ECTO_BENCH_EOF__' > "$HOME/.local/bin/ecto-bench"
#!/usr/bin/env bash
set -euo pipefail
ECTO_HOME_DIR="${ECTO_HOME:-$HOME/.ecto}"
[ -f "$ECTO_HOME_DIR/env.sh" ] && . "$ECTO_HOME_DIR/env.sh" || true
exec python3 "$ECTO_HOME_DIR/bench/kaggle_t4_bench.py" "$@"
__ECTO_BENCH_EOF__
  chmod +x "$HOME/.local/bin/ecto-bench"
  [ -w "/usr/local/bin" ] && ln -sf "$HOME/.local/bin/ecto-bench" "/usr/local/bin/ecto-bench" 2>/dev/null || true
fi

if [ -f "$ECTO_HOME_DIR/bench/compare_engines.py" ]; then
  cat <<'__ECTO_CMP_EOF__' > "$HOME/.local/bin/ecto-compare"
#!/usr/bin/env bash
set -euo pipefail
ECTO_HOME_DIR="${ECTO_HOME:-$HOME/.ecto}"
[ -f "$ECTO_HOME_DIR/env.sh" ] && . "$ECTO_HOME_DIR/env.sh" || true
exec python3 "$ECTO_HOME_DIR/bench/compare_engines.py" "$@"
__ECTO_CMP_EOF__
  chmod +x "$HOME/.local/bin/ecto-compare"
  [ -w "/usr/local/bin" ] && ln -sf "$HOME/.local/bin/ecto-compare" "/usr/local/bin/ecto-compare" 2>/dev/null || true
fi

echo "[5/5] Scanning local models & verifying GPU runtime..."
if [ -x "$ECTO_BIN" ]; then
  "$ECTO_BIN" scan || true
  "$ECTO_BIN" doctor || true
else
  echo "      Skipping CLI checks: ecto binary not built (ecto-bench / ecto-compare still work)."
fi

echo ""
echo "Ecto installed with ALL Wave 1+2+3 speedups enabled by default!"
echo "Try now:"
echo "  ecto run wan-1.3b --prompt \"A sailboat crossing calm fjord waters at dawn\" --compare --output out.mp4"
echo "  ecto-compare --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers --resume"
echo "  ecto-bench   --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers --resume"
echo "  ecto cache stats"
