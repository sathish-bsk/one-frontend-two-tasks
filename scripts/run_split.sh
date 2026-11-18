#!/usr/bin/env bash
# Split front-end diarization (src.diarize_split): enhanced audio for only one pyannote stage.
#   DFN3 and noisereduce, each in its own process on the GPU; levels clean, 5 dB, -5 dB, far-field (sdm).
# Usage on the GPU machine: bash scripts/run_split.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NV_LIBS=$(ls -d "$PWD"/.venv-main/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:-}" REQUIRE_GPU=1
export HF_TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token 2>/dev/null)}"
M=".venv-main/bin/python -m"
LEVELS="clean 5 -5 sdm"

$M src.diarize_split --enhancers dfn --snrs $LEVELS &
a=$!
$M src.diarize_split --enhancers nr --snrs $LEVELS &
b=$!
wait $a; wait $b
$M src.score_der
