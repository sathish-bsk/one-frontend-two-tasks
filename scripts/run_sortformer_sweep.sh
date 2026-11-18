#!/usr/bin/env bash
# Blend-weight sweep for the second diarizer (Sortformer), matching pyannote's: 25 / 75 % raw at 5 dB and far-field.
# Re-creates the AMI sweep blends (deleted for disk), checks them (pyannote on one meeting must reproduce the
# saved RTTM byte for byte), runs Sortformer, re-scores. Usage on the GPU machine: bash scripts/run_sortformer_sweep.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NV_MAIN=$(ls -d "$PWD"/.venv-main/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
NV_NEMO=$(ls -d "$PWD"/.venv-nemo/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
export REQUIRE_GPU=1 HF_TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token 2>/dev/null)}"
M() { LD_LIBRARY_PATH="$NV_MAIN" .venv-main/bin/python -m "$@"; }
N() { LD_LIBRARY_PATH="$NV_NEMO" .venv-nemo/bin/python -m "$@"; }

for w in 25 75; do M src.blend --corpus ami --weight-raw "0.$w" --name "blend_w$w" --snrs 5 sdm; done

rm -rf /root/scheck && mkdir -p /root/scheck
.venv-main/bin/python -c "import yaml; c=yaml.safe_load(open('configs/grid.yaml')); c['paths']['results']='/root/scheck'; yaml.safe_dump(c, open('/root/scheck/cfg.yaml','w'))"
M src.diarize --config /root/scheck/cfg.yaml --conditions blend_w25 --snrs sdm --limit 1 > /dev/null 2>&1
f=$(ls /root/scheck/rttm/blend_w25_sdm/ | head -1)
cmp -s /root/scheck/rttm/blend_w25_sdm/$f results/rttm/blend_w25_sdm/$f && echo "REBUILD CHECK blend_w25/sdm $f: RTTM identical" || echo "REBUILD CHECK blend_w25/sdm $f: RTTM DIFFERS"

N src.diarize_sortformer --conditions blend_w25 blend_w75 --snrs 5 sdm
M src.score_der --system sortformer
M src.plots
