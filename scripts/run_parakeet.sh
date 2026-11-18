#!/usr/bin/env bash
# Second ASR family: Parakeet-TDT 0.6B v2 (src.asr_parakeet) on Svarah, all SNRs x raw/dfn/re/blend.
# Rebuilds the Svarah blend audio first if it was deleted (deterministic: same as the Whisper run).
# Usage on the GPU machine: bash scripts/run_parakeet.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NV_MAIN=$(ls -d "$PWD"/.venv-main/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
NV_NEMO=$(ls -d "$PWD"/.venv-nemo/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
export REQUIRE_GPU=1

.venv-main/bin/python -m src.blend --corpus svarah &      # CPU, alongside the GPU work below
bl=$!
LD_LIBRARY_PATH="$NV_NEMO" .venv-nemo/bin/python -m src.asr_parakeet --conditions raw dfn re --batch-size 32
wait $bl
LD_LIBRARY_PATH="$NV_NEMO" .venv-nemo/bin/python -m src.asr_parakeet --conditions blend --batch-size 32
LD_LIBRARY_PATH="$NV_MAIN" .venv-main/bin/python -m src.score_wer
