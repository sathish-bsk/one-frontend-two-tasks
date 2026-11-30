#!/usr/bin/env bash
# Create the three Python 3.11 venvs on a Linux GPU machine (Vast.ai RTX 4080 / RTX 4080 SUPER, CUDA 12.x image).
# Docker-in-docker is usually unavailable there, so the Makefile runs with MODE=native.
#   bash scripts/setup_vast.sh && export HF_TOKEN=...   then   make MODE=native <step>
set -euo pipefail
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
# git is required at run time: DeepFilterNet calls it when loading its model.
apt-get update -qq && apt-get install -y -qq ffmpeg libsndfile1 git git-lfs make curl >/dev/null || true
for tool in git make curl; do command -v $tool >/dev/null || { echo "missing $tool: install it before continuing" >&2; exit 1; }; done
CU=https://download.pytorch.org/whl/cu128
# Some Vast CUDA images register an older forward-compat libcuda (cuda-*/compat) ahead of the host driver;
# torch then fails with CUDA error 803 ("unsupported display driver / cuda driver combination"). Use the host driver.
for f in $(grep -l compat /etc/ld.so.conf.d/* 2>/dev/null); do mv "$f" "$f.disabled"; done; ldconfig 2>/dev/null || true

# The CUDA wheels are large (cuBLAS alone ~570 MB) and NVIDIA's server can time out. Long timeouts plus
# retries; finished downloads stay in uv's cache, so a retry only fetches what is still missing.
export UV_HTTP_TIMEOUT=600
retry() { for i in 1 2 3 4 5; do "$@" && return 0; echo "attempt $i failed: $*; retrying in 20 s" >&2; sleep 20; done; return 1; }

uv venv --allow-existing -p 3.11 .venv-main
retry uv pip install -p .venv-main torch==2.8.0 torchaudio==2.8.0 --index-url $CU
retry uv pip install -p .venv-main -r requirements/main.txt

uv venv --allow-existing -p 3.11 .venv-dfn
retry uv pip install -p .venv-dfn torch==2.8.0 torchaudio==2.8.0 --index-url $CU
retry uv pip install -p .venv-dfn -r requirements/dfn.txt

# SKIP_RE=1 / SKIP_QUALITY=1: leave out the Resemble-Enhance and quality-metric envs (not needed by scripts/run_gaps.sh;
# the RE env needs a slow deepspeed source build).
if [ "${SKIP_RE:-0}" != 1 ]; then
CU121=https://download.pytorch.org/whl/cu121
uv venv --allow-existing -p 3.11 .venv-re
retry uv pip install -p .venv-re torch==2.1.1 torchaudio==2.1.1 torchvision==0.16.1 --index-url $CU121
retry uv pip install -p .venv-re -r requirements/re.txt
# deepspeed 0.12.4 builds from source with --no-build-isolation, so its build tools must already be in
# the venv (uv venvs start empty; a pip venv would have setuptools). setuptools<70 keeps pkg_resources.
retry uv pip install -p .venv-re "setuptools<70" wheel packaging ninja py-cpuinfo psutil
# deepspeed's setup.py runs `$CUDA_HOME/bin/nvcc -V` whenever /usr/local/cuda exists. nvidia/cuda *runtime*
# images have that folder but no nvcc, so add just the compiler package matching the image's CUDA version.
if [ -d /usr/local/cuda ] && [ ! -x /usr/local/cuda/bin/nvcc ] && [ -n "${CUDA_VERSION:-}" ]; then
  nvcc_pkg="cuda-nvcc-$(echo "$CUDA_VERSION" | cut -d. -f1)-$(echo "$CUDA_VERSION" | cut -d. -f2)"
  apt-get install -y -qq "$nvcc_pkg" >/dev/null || true
  [ -x /usr/local/cuda/bin/nvcc ] || { echo "/usr/local/cuda has no nvcc and $nvcc_pkg did not install" >&2; exit 1; }
fi
retry uv pip install -p .venv-re --no-build-isolation deepspeed==0.12.4
retry uv pip install -p .venv-re --no-deps resemble-enhance
fi

# CPU-only env for src.quality (make quality). pesq compiles against numpy + cython, hence the two steps.
if [ "${SKIP_QUALITY:-0}" != 1 ]; then
uv venv --allow-existing -p 3.11 .venv-quality
retry uv pip install -p .venv-quality $(grep -v '^pesq' requirements/quality.txt | sed 's/#.*//' | xargs)
retry uv pip install -p .venv-quality --no-build-isolation pesq
fi

# Second diarization system (src.diarize_sortformer) and extra enhancer (src.enhance_demucs, in .venv-main).
uv venv --allow-existing -p 3.11 .venv-nemo
retry uv pip install -p .venv-nemo torch==2.8.0 torchaudio==2.8.0 --index-url $CU
retry uv pip install -p .venv-nemo -r requirements/nemo.txt
retry uv pip install -p .venv-main --no-deps denoiser==0.1.5 julius==0.2.8
# Spectral gating (src.enhance_nr) in .venv-main; versions as recorded from the original run (results/env/pip-main.txt).
retry uv pip install -p .venv-main noisereduce==3.0.3 matplotlib==3.11.2 joblib==1.6.0 contourpy==1.3.3 cycler==0.12.1 \
  fonttools==4.68.0 kiwisolver==1.5.1 pillow==13.0.0 pyparsing==3.3.3 python-dateutil==4.0.0

# LOCK_FROM_RECORD=1 (scripts/run_gaps.sh): pin every package to the versions recorded from the original run
# (results/env/pip-<env>.txt), so re-created results can match the saved ones exactly.
if [ "${LOCK_FROM_RECORD:-0}" = 1 ]; then
  for e in main dfn nemo; do
    retry uv pip install -p .venv-$e -r results/env/pip-$e.txt --extra-index-url $CU --index-strategy unsafe-best-match
  done
fi

uv cache clean  # ~10 GB of downloaded wheels, no longer needed once the venvs exist

for e in main dfn re nemo; do [ -x .venv-$e/bin/python ] || continue; .venv-$e/bin/python -c "import torch; print('$e', torch.__version__, 'cuda', torch.cuda.is_available())"; done
