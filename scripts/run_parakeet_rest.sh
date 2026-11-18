#!/usr/bin/env bash
# Parakeet-TDT 0.6B v2 on everything else Whisper large-v3 was run on:
#   1. blend-weight sweep (10/25/75 % raw) on Svarah at 0 and 5 dB
#   2. Demucs DNS64 on Svarah, all SNRs
#   3. DFN3 with 12 dB limit (C4) on Svarah, all SNRs
#   4. AMI WER: far-field raw/dfn/blend/dfn_lim12 and headset raw (needs DFN 12 dB on AMI far-field)
# Enhanced audio deleted earlier for disk space is re-created with the same code and settings, and each
# re-created set is checked: Whisper large-v3 on 60 files must reproduce the saved Whisper transcripts.
# Each set is deleted again after Parakeet has transcribed it (disk). Usage: bash scripts/run_parakeet_rest.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NV_MAIN=$(ls -d "$PWD"/.venv-main/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
NV_NEMO=$(ls -d "$PWD"/.venv-nemo/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
export REQUIRE_GPU=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M() { LD_LIBRARY_PATH="$NV_MAIN" .venv-main/bin/python -m "$@"; }
N() { LD_LIBRARY_PATH="$NV_NEMO" .venv-nemo/bin/python -m "$@"; }
SV=data/audio/svarah

check() {  # check <condition> <snr>: Whisper on 60 re-created files == saved Whisper transcripts
  local cfg=/root/rcheck/cfg.yaml; rm -rf /root/rcheck; mkdir -p /root/rcheck
  .venv-main/bin/python -c "import yaml; c=yaml.safe_load(open('configs/grid.yaml')); c['paths']['results']='/root/rcheck'; yaml.safe_dump(c, open('$cfg','w'))"
  M src.asr --config $cfg --model large-v3 --conditions "$1" --snrs "$2" --limit 60 > /dev/null 2>&1
  .venv-main/bin/python - "$1" "$2" <<'PY'
import sys, pandas as pd
c, s = sys.argv[1], sys.argv[2]; lab = s if s == "clean" else f"{s}db"
a = pd.read_csv(f"/root/rcheck/hyp/large-v3__{c}__{lab}.csv", keep_default_na=False).set_index("utt_id").hyp
b = pd.read_csv(f"results/hyp/large-v3__{c}__{lab}.csv", keep_default_na=False).set_index("utt_id").hyp.reindex(a.index)
print(f"REBUILD CHECK {c}/{lab}: {(a == b).sum()} of {len(a)} Whisper transcripts identical", flush=True)
PY
}

# 1. blend-weight sweep
for w in 10 25 75; do M src.blend --corpus svarah --weight-raw 0.$w --name blend_w$w --snrs 0 5; done
check blend_w25 5
N src.asr_parakeet --conditions blend_w10 blend_w25 blend_w75 --snrs 0 5 --batch-size 32
rm -rf $SV/*/blend_w10 $SV/*/blend_w25 $SV/*/blend_w75

# 2. Demucs
M src.enhance_demucs --corpus svarah
check demucs 5
N src.asr_parakeet --conditions demucs --batch-size 32
rm -rf $SV/*/demucs

# 3. DFN 12 dB limit (C4), Svarah
LD_LIBRARY_PATH="$NV_MAIN" DFN='.venv-dfn/bin/python -m' bash scripts/dfn_parallel.sh svarah --atten-lim 12
check dfn_lim12 5
N src.asr_parakeet --conditions dfn_lim12 --batch-size 32
rm -rf $SV/*/dfn_lim12

# 4. AMI (DFN 12 dB limit re-created for far-field only)
LD_LIBRARY_PATH="$NV_MAIN" DFN='.venv-dfn/bin/python -m' bash scripts/dfn_parallel.sh ami --atten-lim 12 --config configs/ami_sdm.yaml
N src.asr_ami --model parakeet-tdt-0.6b-v2 --conditions raw dfn blend dfn_lim12 --snrs sdm
N src.asr_ami --model parakeet-tdt-0.6b-v2 --conditions raw --snrs clean

M src.score_wer
M src.asr_ami --score
M src.plots
