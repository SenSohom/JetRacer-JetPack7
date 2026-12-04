#!/usr/bin/env bash
# One-time setup for ARM64 Linux with an NVIDIA GPU (DGX Spark / GB10, CUDA 13 driver).
# The package's bundled Python (python/) is x86-64 only, so this builds a native environment in .venv/.
# The launch scripts use .venv/ automatically once it exists.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip
# PyTorch with CUDA 13 for aarch64 (tested: torch 2.14.1 / torchvision 0.29.1 on a GB10)
.venv/bin/pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install -r requirements.txt pytest

TORCH_HOME="$HERE/cache/torch" PYTHONNOUSERSITE=1 .venv/bin/python tools/check_install.py
