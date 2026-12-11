"""Kaggle kernel used by .github/workflows/gpu-t4.yml. __BRANCH__ and __MODEL__ are filled in by the workflow."""
import subprocess
import sys

BRANCH = "__BRANCH__"
MODEL = "__MODEL__"
REPO = "https://raw.githubusercontent.com/SVJSimplify/Ecto-Inference-Engine"


def sh(cmd: str) -> int:
    print("+", cmd, flush=True)
    return subprocess.call(cmd, shell=True, executable="/bin/bash")


sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
code = sh(f"set -o pipefail; curl -fsSL {REPO}/{BRANCH}/install.sh | ECTO_BRANCH={BRANCH} bash 2>&1 | tee /kaggle/working/install.log")
if code:
    sys.exit(code)
sh("ecto --version && ecto doctor")
sys.exit(sh(f"python ~/.ecto/repo/bench/record.py --model {MODEL} --size 480p --seconds 2 --out-dir /kaggle/working/results"))
