#!/usr/bin/env bash
# Low-SNR diarization test: is there a noise level where enhancement starts to HELP diarization?
# (EDM 2025 found denoising cut missed speech in very noisy classrooms; our AMI grid stopped at 5 dB.)
#   AMI at 0 and -5 dB (configs/lowsnr.yaml) x {raw, dfn, blend, nr}; nr (noisereduce) also at the main levels.
#   Diarized with pyannote and Sortformer; DER for both; quality metrics (incl. speech-turn attenuation).
# Usage on the GPU machine: bash scripts/run_lowsnr.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NV_LIBS=$(ls -d "$PWD"/.venv-main/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:-}" REQUIRE_GPU=1
export HF_TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token 2>/dev/null)}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=".venv-main/bin/python -m"; Q=".venv-quality/bin/python -m"; SF=".venv-nemo/bin/python -m src.diarize_sortformer"
LOW="--config configs/lowsnr.yaml"

$M src.mix --corpus ami $LOW
DFN='.venv-dfn/bin/python -m' bash scripts/dfn_parallel.sh ami $LOW &
dfn=$!
$M src.enhance_nr --corpus ami $LOW --workers 6          # CPU, alongside DFN
$M src.enhance_nr --corpus ami --workers 6               # nr at clean / 10 / 5 dB / far-field too
wait $dfn
$M src.blend --corpus ami $LOW

# pyannote and Sortformer side by side (different processes; both fit in GPU memory)
$M src.diarize $LOW --conditions raw dfn blend nr &
pa=$!
( $SF $LOW --conditions raw dfn blend nr && $SF --conditions nr ) &
sf=$!
$M src.diarize --conditions nr
wait $pa; wait $sf

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$Q src.quality --corpus ami $LOW --tag _lowsnr --workers 10 --skip-dnsmos --conditions raw dfn blend nr
$Q src.quality --corpus ami --tag _nr --workers 10 --skip-dnsmos --conditions nr
$M src.score_der
$M src.score_der --system sortformer
$M src.plots
