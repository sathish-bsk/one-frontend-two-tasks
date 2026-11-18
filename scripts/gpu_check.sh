#!/usr/bin/env bash
# GPU preflight (~3 min). Run right after setup_vast.sh:  make MODE=native gpu-check
# Everything that could waste paid GPU time is checked once, cheaply. If anything FAILs, fix it or
# destroy the instance before starting the real run.
# MAIN / DFN / RE are the python commands for the three envs (passed in by the Makefile).
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"  # uv, as installed by setup_vast.sh
: "${MAIN:?run via make}" "${DFN:?run via make}" "${RE:?run via make}"
fail=0
pass() { echo "  PASS  [machine] $1"; }
bad()  { echo "  FAIL  [machine] $1"; fail=$((fail + 1)); }

echo "== machine"
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  pass "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
  cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)
  # torch 2.8 cu128 wheels; drivers reporting CUDA >= 12.8 are the supported case
  if [ -n "$cuda" ] && [ "$(printf '%s\n12.8\n' "$cuda" | sort -V | head -1)" = "12.8" ]; then
    pass "driver supports CUDA $cuda (need >= 12.8)"
  else
    bad "driver supports CUDA ${cuda:-?}; need >= 12.8 for torch cu128 (pick another instance)"
  fi
elif [ "${ALLOW_CPU:-0}" = "1" ]; then
  pass "no nvidia-smi (ALLOW_CPU=1)"
else
  bad "nvidia-smi not found or failing: no usable GPU"
fi

for tool in git make curl ffmpeg; do
  if command -v $tool >/dev/null; then pass "$tool installed"; else bad "$tool missing (apt-get install -y $tool)"; fi
done

free_gb=$(df -Pk . | awk 'NR==2 {print int($4/1024/1024)}')
# ~40 GB of generated float audio + ~11 GB of data and models, with margin (rent a 100 GB disk)
if [ "$free_gb" -ge 60 ]; then pass "free disk ${free_gb} GB (need >= 60)"; else bad "free disk ${free_gb} GB; need >= 60 (float audio; rent 100 GB)"; fi

if [ -n "${HF_TOKEN:-}" ]; then pass "HF_TOKEN is set"; else bad "HF_TOKEN not set (export HF_TOKEN=... or save it with huggingface-cli login)"; fi

if curl -sIL --fail --max-time 30 https://www.openslr.org/resources/17/musan.tar.gz >/dev/null; then
  pass "MUSAN download reachable"
else
  bad "MUSAN URL not reachable (openslr.org)"
fi
if curl -sI --fail --max-time 30 https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/EN2002a/audio/EN2002a.Array1-01.wav >/dev/null; then
  pass "AMI mirror reachable"
else
  bad "AMI mirror not reachable"
fi

ENVS="main dfn"; [ "${SKIP_RE:-0}" = 1 ] || ENVS="$ENVS re"   # SKIP_RE=1: run without Resemble-Enhance (scripts/run_gaps.sh)
for env in $ENVS; do
  echo "== env $env"
  case $env in main) py=$MAIN ;; dfn) py=$DFN ;; re) py=$RE ;; esac
  eval "$py src.gpu_check $env" 2>"/tmp/gpu_check_$env.err" || { n=$?; fail=$((fail + n)); echo "  (details: /tmp/gpu_check_$env.err)"; }
done

# Record the exact software and hardware for the paper's reproducibility note. Results can differ in
# the last decimal between machines/OS images (floating-point rounding), so every cell of the grid
# must come from the one environment recorded here.
mkdir -p results/env
nvidia-smi > results/env/nvidia-smi.txt 2>&1 || true
uname -a > results/env/os.txt; cat /etc/os-release >> results/env/os.txt 2>/dev/null || true
for env in main dfn re; do
  if [ -x ".venv-$env/bin/python" ]; then uv pip freeze -p ".venv-$env" > "results/env/pip-$env.txt" 2>/dev/null || true; fi
done
echo "environment recorded in results/env/"

echo
if [ "$fail" -eq 0 ]; then
  echo "GPU CHECK PASSED: safe to start the full run."
else
  echo "GPU CHECK FAILED: $fail problem(s). Do not start the full run."
fi
exit "$fail"
