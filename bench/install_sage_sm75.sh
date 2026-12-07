#!/usr/bin/env bash
# Build a Turing (sm_75 / T4 / RTX 20xx) port of SageAttention (int8 attention) from source.
#
# Upstream SageAttention needs sm_80+. This builds the community SM75 port
# (github.com/Ph0rk0z/SageAttention2, Apache-2.0 like upstream). UNVERIFIED by Ecto: its own notes say it
# may not beat the stock kernel; bench/attn_bench.py measures that ("sageattn_int8" row) and Ecto only
# uses it when you pass --attn sage.
#
#   bash bench/install_sage_sm75.sh          (~5-15 min of compiling on Kaggle)
set -euo pipefail
SRC="${ECTO_HOME:-$HOME/.ecto}/tools/SageAttention2-sm75"
if [ ! -d "$SRC/.git" ]; then
  git clone --depth 1 -b updates https://github.com/Ph0rk0z/SageAttention2.git "$SRC" 2>/dev/null \
    || git clone --depth 1 https://github.com/Ph0rk0z/SageAttention2.git "$SRC"
fi
cd "$SRC"
command -v nvcc >/dev/null || { echo "nvcc (CUDA toolkit) not found: can't compile CUDA kernels here."; exit 1; }
export TORCH_CUDA_ARCH_LIST="7.5" MAX_JOBS="${MAX_JOBS:-4}" EXT_PARALLEL="${EXT_PARALLEL:-1}" NVCC_APPEND_FLAGS="--threads 2"
python -m pip install --no-build-isolation -v . 2>&1 | tail -5
python - <<'PY'
import torch
from sageattention import sageattn
q = torch.randn(1, 12, 4096, 128, device="cuda", dtype=torch.float16)
ref = torch.nn.functional.scaled_dot_product_attention(q, q, q)
out = sageattn(q, q, q, tensor_layout="HND", is_causal=False)
err = float((out.float() - ref.float()).norm() / ref.float().norm())
print(f"sageattn on {torch.cuda.get_device_name(0)}: relative error {100 * err:.2f}% "
      f"({'OK' if err < 0.05 else 'TOO HIGH - do not use'})")
PY
echo "Next: python bench/attn_bench.py --only sdpa_mem_efficient,sageattn_int8"
