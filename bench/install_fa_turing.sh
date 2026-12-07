#!/usr/bin/env bash
# Build ssiu/flash-attention-turing: FlashAttention-2 for Turing (sm_75 / T4 / RTX 20xx), from source.
#
# Its README reports up to 2.19x faster forward attention than PyTorch SDPA on a T4 (head dims 64/96/128,
# fp16). Ecto has NOT measured it yet, and the repository has no licence file, so Ecto does not ship it:
# you build it yourself with this script and opt in with --attn fa-turing.
#
#   bash bench/install_fa_turing.sh          (several minutes of compiling on Kaggle)
set -euo pipefail
SRC="${ECTO_HOME:-$HOME/.ecto}/tools/flash-attention-turing"
REV=9ef98fcb506bb1e2fe3cece50935e2935bf6b124
if [ ! -d "$SRC/.git" ]; then
  git clone https://github.com/ssiu/flash-attention-turing.git "$SRC"
fi
cd "$SRC" && git fetch -q origin && git checkout -q "$REV"
command -v nvcc >/dev/null || { echo "nvcc (CUDA toolkit) not found: can't compile CUDA kernels here."; exit 1; }
export TORCH_CUDA_ARCH_LIST="7.5" MAX_JOBS="${MAX_JOBS:-2}" CC=gcc CXX=g++
python -m pip install -q ninja wheel setuptools
python -m pip install --no-build-isolation -v . 2>&1 | tail -5
cd "$SRC"  # the Python wrapper (flash_attention_interface.py) lives here; Ecto adds this folder to its path
python - <<'PY'
import torch, time
from flash_attention_interface import flash_attn_func
q = torch.randn(1, 14040, 12, 128, device="cuda", dtype=torch.float16)
ref = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2)).transpose(1, 2)
out = flash_attn_func(q, q, q)
err = float((out.float() - ref.float()).norm() / ref.float().norm())
def bench(fn):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(5): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / 5 * 1000
t_fa = bench(lambda: flash_attn_func(q, q, q))
t_sd = bench(lambda: torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2)))
print(f"fa-turing on {torch.cuda.get_device_name(0)}: error {100 * err:.3f}% "
      f"({'OK' if err < 0.01 else 'TOO HIGH - do not use'}); 14k tokens: {t_fa:.0f} ms vs SDPA {t_sd:.0f} ms")
PY
echo "Use it with: --attn fa-turing"
