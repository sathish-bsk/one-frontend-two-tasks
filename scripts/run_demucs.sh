#!/usr/bin/env bash
# Extra enhancer: Demucs DNS64 -> Whisper large-v3 (Svarah, all SNRs) and pyannote (AMI, all levels),
# then quality metrics and re-scoring. Usage on the GPU machine: bash scripts/run_demucs.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NV_LIBS=$(ls -d "$PWD"/.venv-main/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:-}" REQUIRE_GPU=1
export HF_TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token 2>/dev/null)}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M=".venv-main/bin/python -m"; Q=".venv-quality/bin/python -m"

$M src.enhance_demucs --corpus svarah
$M src.enhance_demucs --corpus ami
$M src.asr --model large-v3 --conditions demucs
$M src.diarize --conditions demucs
for c in svarah ami; do
  $Q src.dnsmos --corpus $c --tag _demucs --conditions demucs
  $Q src.quality --corpus $c --tag _demucs --skip-dnsmos --workers 10 --conditions demucs
done
$M src.score_wer
$M src.score_der
$M src.plots
