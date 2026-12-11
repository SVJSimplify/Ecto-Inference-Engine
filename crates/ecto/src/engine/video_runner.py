#!/usr/bin/env python3
"""Ecto video runtime entry point.

The code lives in the ecto_runtime package next to this file. This file keeps the old command line
(`python video_runner.py --model ... --prompt ...`) and the old module interface working: scripts that
load it as a module still find every runtime function and class on it.
"""
import importlib
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from ecto_runtime import MODULES  # noqa: E402

for _name in MODULES:
    _mod = importlib.import_module(f"ecto_runtime.{_name}")
    globals().update({k: v for k, v in vars(_mod).items() if not k.startswith("__")})

if __name__ == "__main__":
    main()  # noqa: F821 (defined by ecto_runtime.cli, copied in above)
