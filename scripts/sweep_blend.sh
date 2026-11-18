#!/usr/bin/env bash
# Extra experiment: how much raw audio should go back into the DeepFilterNet3 output?
# blend_wNN = NN% raw + (100-NN)% DFN3. 0% (= dfn), 50% (= blend) and 100% (= raw) exist from `make full`.
#   Svarah: raw weights 10/25/75 % at 0, 5, 10 dB -> Whisper large-v3 and small
#   AMI:    raw weights 25/75 % at 5 dB and far-field -> pyannote
# ASR and diarization run side by side on the GPU. Usage on the GPU machine: bash scripts/sweep_blend.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NV_LIBS=$(ls -d "$PWD"/.venv-main/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
MAIN() { LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:-}" .venv-main/bin/python -m "$@"; }
export REQUIRE_GPU=1 HF_TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token 2>/dev/null)}"

# keep the main run's timing logs (Table/RTF) apart from the sweep's
[ -d results/timing.main ] || cp -r results/timing results/timing.main

for w in 10 25 75; do
  MAIN src.blend --corpus svarah --weight-raw "0.$w" --name "blend_w$w" --snrs 0 5 10
done
for w in 25 75; do
  MAIN src.blend --corpus ami --weight-raw "0.$w" --name "blend_w$w" --snrs 5 sdm
done

( MAIN src.asr --model large-v3 --conditions blend_w10 blend_w25 blend_w75 --snrs 0 5 10 &&
  MAIN src.asr --model small    --conditions blend_w10 blend_w25 blend_w75 --snrs 0 5 10 ) &
asr=$!
MAIN src.diarize --conditions blend_w25 blend_w75 --snrs 5 sdm &
dia=$!
wait $asr; wait $dia

rm -rf results/timing_sweep && mv results/timing results/timing_sweep && mv results/timing.main results/timing

MAIN src.score_wer
MAIN src.score_der
MAIN src.plots
