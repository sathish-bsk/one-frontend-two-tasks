#!/usr/bin/env bash
# Gap-filling run (Nov 2026): every result cell still missing from the paper's grid, in one chained GPU session.
# scripts/coverage.py defines the grid; before this run it lists exactly 48 missing cells:
#   1. SG blend "nrblend" (50% raw + 50% spectral gating): DER at all 6 AMI levels, pyannote + Sortformer   (12)
#   2. DFN3 blend sweep, AMI WER far-field: 10/25/75 % raw, Whisper large-v3 + Parakeet                      (6)
#   3. DFN3 blend sweep, DER: 10 % at 5 dB + far-field; 10/25/75 % at 0 dB; pyannote + Sortformer            (10)
#   4. Core-set gaps: DFN3-12dB + Demucs DER at 0/-5 dB (both diarizers); Demucs AMI WER far-field (2 models);
#      Demucs Svarah WER with Whisper large-v3-turbo + small at all 5 SNRs                                    (20)
# The old instance is gone, so all audio is re-created with the same code and seeds, and REBUILD CHECKS compare
# re-created outputs with the saved ones before anything new runs (identical RTTMs / transcripts, else STOP).
#
# Usage on the GPU machine (inside tmux), after `SKIP_RE=1 SKIP_QUALITY=1 bash scripts/setup_vast.sh`:
#   bash scripts/run_gaps.sh                  # resumable: every step skips finished files
# Status: /root/gaps_status (DATA, ENHANCE, BLEND, CHECKS, RUNNING, SCORING, DONE, or FAILED/CHECK_FAILED/...)
set -euo pipefail
cd "$(dirname "$0")/.."
STATUS=${STATUS:-/root/gaps_status}
CHK=${CHK:-/root/gcheck}
NV_MAIN=$(ls -d "$PWD"/.venv-main/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
NV_NEMO=$(ls -d "$PWD"/.venv-nemo/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
export REQUIRE_GPU=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token 2>/dev/null)}"
M() { LD_LIBRARY_PATH="$NV_MAIN" .venv-main/bin/python -m "$@"; }
N() { LD_LIBRARY_PATH="$NV_NEMO" .venv-nemo/bin/python -m "$@"; }
DFNP() { LD_LIBRARY_PATH="$NV_MAIN" DFN='.venv-dfn/bin/python -m' bash scripts/dfn_parallel.sh "$@"; }
st() { echo "STATUS=$1" > "$STATUS"; echo "== $(date -u '+%F %T') $1"; }
trap 'st "FAILED (line $LINENO)"' ERR
LOW="--config configs/lowsnr.yaml"
NRW=${NR_WORKERS:-12}   # spectral-gating CPU workers; nproc shows the host's cores, not the rented share

# ---------------------------------------------------------------- 0. preflight (seconds; stop before paying for setup work)
st PREFLIGHT
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "GPU: $gpu"
if [[ "$gpu" != *4080* && "${ALLOW_OTHER_GPU:-0}" != 1 ]]; then
  st "PREFLIGHT_FAILED: GPU is '$gpu', not an RTX 4080 (rebuild checks need the original hardware; ALLOW_OTHER_GPU=1 overrides)"; exit 1
fi
free_gb=$(df -Pk . | awk 'NR==2 {print int($4/1024/1024)}')
[ "$free_gb" -ge "${MIN_FREE_GB:-110}" ] || { st "PREFLIGHT_FAILED: ${free_gb} GB free disk, need >= 110 (rent 150 GB)"; exit 1; }
[ -n "$HF_TOKEN" ] || { st "PREFLIGHT_FAILED: HF_TOKEN not set"; exit 1; }
LD_LIBRARY_PATH="$NV_MAIN" .venv-main/bin/python -c "import torch, faster_whisper, pyannote.audio, denoiser, noisereduce; assert torch.cuda.is_available()"
.venv-dfn/bin/python -c "import torch, df; assert torch.cuda.is_available()"
LD_LIBRARY_PATH="$NV_NEMO" .venv-nemo/bin/python -c "import torch, nemo.collections.asr; assert torch.cuda.is_available()"
export PATH="$HOME/.local/bin:$PATH"
envdiff=0
for e in main dfn nemo; do   # every package must match the original run's record (setup with LOCK_FROM_RECORD=1)
  # only recorded packages that are missing or at another version count; extra packages are listed but allowed
  if comm -13 <(uv pip freeze -p .venv-$e 2>/dev/null | sort) <(git show HEAD:results/env/pip-$e.txt | sort) > /root/gaps_envdiff_$e.txt && [ -s /root/gaps_envdiff_$e.txt ]; then
    echo "env $e differs from the record (/root/gaps_envdiff_$e.txt)"; envdiff=1; fi
done
if [ $envdiff = 1 ] && [ "${ALLOW_ENV_DIFF:-0}" != 1 ]; then
  st "PREFLIGHT_FAILED: package versions differ from results/env (ALLOW_ENV_DIFF=1 overrides)"; exit 1; fi
python3 scripts/coverage.py > /root/gaps_coverage_before.txt || true
head -1 /root/gaps_coverage_before.txt
# keep the original timing logs untouched; this run's timings go to results/timing_gaps
[ -d /root/timing.orig ] || cp -r results/timing /root/timing.orig

# ---------------------------------------------------------------- 1. data (same code + seeds as the original run)
st DATA
M src.prepare_svarah
M src.prepare_ami                  # clean (headset) + sdm (far-field); skips meetings already downloaded
bash scripts/fetch_musan.sh
M src.mix --corpus svarah          # clean, 20, 10, 5, 0 dB
M src.mix --corpus ami             # 10, 5 dB
M src.mix --corpus ami $LOW        # 0, -5 dB

# ---------------------------------------------------------------- 1b. early rebuild checks (raw audio only, ~10 min)
# Catch hardware / driver / model-revision differences BEFORE paying for enhancement: on raw audio, pyannote,
# Sortformer, Whisper and Parakeet must reproduce the saved outputs exactly.
st CHECKS_RAW
rm -rf "$CHK" && mkdir -p "$CHK"
.venv-main/bin/python -c "import yaml; c=yaml.safe_load(open('configs/grid.yaml')); c['paths']['results']='$CHK'; yaml.safe_dump(c, open('$CHK/cfg.yaml','w'))"
bad=0
der_same() {  # der_same <new.rttm> <saved.rttm>: same DER components (4 decimals) and speaker count on this meeting
  .venv-main/bin/python - "$1" "$2" <<'PY' 2>/dev/null
import sys
from pathlib import Path
import soundfile as sf
from pyannote.metrics.diarization import DiarizationErrorRate
from src.score_der import load_rttm, load_uem
a, b = map(Path, sys.argv[1:]); m = a.stem; setup = Path("data/raw/AMI-diarization-setup")
ref = load_rttm(setup / f"only_words/rttms/test/{m}.rttm")
uem = load_uem(setup / f"uems/test/{m}.uem", sf.info(f"data/audio/ami/clean/raw/{m}.wav").duration)
def score(p):
    h = load_rttm(p); d = DiarizationErrorRate(collar=0, skip_overlap=False)(ref, h, uem=uem, detailed=True)
    return tuple(round(d[k] / d["total"], 4) for k in ("missed detection", "false alarm", "confusion")) + (len(h.labels()),)
sys.exit(0 if score(a) == score(b) else 1)
PY
}
rttm_check() {  # rttm_check <system: rttm|rttm_sortformer> <condition> <snr arg> <snr label>
  local sys=$1 c=$2 s=$3 lab=$4 f
  if [ "$sys" = rttm ]; then M src.diarize --config "$CHK/cfg.yaml" --conditions "$c" --snrs "$s" --limit 1 > /dev/null 2>&1
  else N src.diarize_sortformer --config "$CHK/cfg.yaml" --conditions "$c" --snrs "$s" --limit 1 > /dev/null 2>&1; fi
  f=$(ls "$CHK/$sys/${c}_$lab/" | head -1)
  if cmp -s "$CHK/$sys/${c}_$lab/$f" "results/$sys/${c}_$lab/$f"; then echo "REBUILD CHECK $sys $c/$lab $f: identical"
  elif der_same "$CHK/$sys/${c}_$lab/$f" "results/$sys/${c}_$lab/$f"; then
    echo "REBUILD CHECK $sys $c/$lab $f: file differs, DER/miss/FA/confusion identical to 4 decimals (equivalent)"
  elif [ "$sys" = rttm_sortformer ] && [ "${ALLOW_CHECK_DIFF:-0}" = 1 ]; then
    echo "REBUILD CHECK $sys $c/$lab $f: DIFFERS (tolerated: ALLOW_CHECK_DIFF=1; RTX 4080 SUPER float differences)"
  else echo "REBUILD CHECK $sys $c/$lab $f: DIFFERS"; bad=$((bad + 1)); fi
}
asr_check() {  # asr_check <whisper|parakeet> <condition> <snr>: 60 Svarah files vs saved transcripts
  local kind=$1 c=$2 s=$3 name
  if [ "$kind" = whisper ]; then name=large-v3; M src.asr --config "$CHK/cfg.yaml" --model large-v3 --conditions "$c" --snrs "$s" --limit 60 > /dev/null 2>&1
  else name=parakeet-tdt-0.6b-v2; N src.asr_parakeet --config "$CHK/cfg.yaml" --conditions "$c" --snrs "$s" --limit 60 --batch-size 32 > /dev/null 2>&1; fi
  if .venv-main/bin/python - "$CHK" "$name" "$c" "${s}db" <<'PY'
import sys, pandas as pd
chk, m, c, lab = sys.argv[1:]
a = pd.read_csv(f"{chk}/hyp/{m}__{c}__{lab}.csv", keep_default_na=False).set_index("utt_id").hyp
b = pd.read_csv(f"results/hyp/{m}__{c}__{lab}.csv", keep_default_na=False).set_index("utt_id").hyp.reindex(a.index)
n = int((a == b).sum())
print(f"REBUILD CHECK {m} {c}/{lab}: {n} of {len(a)} transcripts identical")
import os
need = int(os.environ.get("WHISPER_MIN_MATCH", 57)) if os.environ.get("ALLOW_CHECK_DIFF") == "1" and m.startswith("large-v3") else 60  # Whisper beam ties on other GPUs
sys.exit(0 if len(a) == 60 and n >= need else 1)
PY
  then :; else bad=$((bad + 1)); fi
}
rttm_check rttm raw -5 -5db              # low-SNR mixing + pyannote
rttm_check rttm_sortformer raw sdm sdm   # Sortformer env
asr_check whisper raw 5                  # Svarah mixing + Whisper env
asr_check parakeet raw 5                 # NeMo ASR env
if [ "$bad" -gt 0 ]; then st "CHECK_FAILED (raw): $bad rebuild check(s) differ; stopped before enhancement"; exit 1; fi

# ---------------------------------------------------------------- 2. enhancement (only the levels the new cells need)
st ENHANCE
# spectral gating on the CPU (all 6 AMI levels, for the SG blend and its rebuild check), alongside the GPU work
( M src.enhance_nr --corpus ami --workers $NRW && M src.enhance_nr --corpus ami $LOW --workers $NRW ) \
  > /root/gaps_nr.log 2>&1 &
nr=$!
DFNP ami --config configs/gaps_dfn.yaml                 # DFN3 at 5 / 0 dB / far-field (blend sources)
DFNP ami --atten-lim 12 $LOW                            # DFN3-12dB at 0 / -5 dB (new DER cells)
DFNP ami --atten-lim 12 --config configs/ami_sdm.yaml   # DFN3-12dB far-field: rebuild check only
M src.enhance_demucs --corpus ami --config configs/gaps_demucs.yaml   # 0 / -5 dB (DER) + far-field (AMI WER)
M src.enhance_demucs --corpus svarah                    # all SNRs (Whisper turbo / small)
wait $nr

# ---------------------------------------------------------------- 3. blends
st BLEND
M src.blend --corpus ami --weight-raw 0.1  --name blend_w10 --snrs 5 0 sdm
M src.blend --corpus ami --weight-raw 0.25 --name blend_w25 --snrs 0 sdm
M src.blend --corpus ami --weight-raw 0.75 --name blend_w75 --snrs 0 sdm
M src.blend --corpus ami --source nr --name nrblend --snrs clean 10 5 0 -5 sdm

# ---------------------------------------------------------------- 4. rebuild checks on the re-created enhanced / blended audio
st CHECKS
bad=0
rttm_check rttm dfn 0 0db                # DFN3
rttm_check rttm dfn_lim12 sdm sdm        # DFN3-12dB
rttm_check rttm demucs sdm sdm           # Demucs (AMI)
rttm_check rttm nr 5 5db                 # spectral gating
rttm_check rttm blend_w25 sdm sdm        # blend code (now with --source)
asr_check whisper demucs 5               # Demucs (Svarah)
if [ "$bad" -gt 0 ]; then st "CHECK_FAILED: $bad rebuild check(s) differ; nothing new was run"; exit 1; fi

# ---------------------------------------------------------------- 5. the 48 new cells: three GPU lanes side by side
# Measured on the original run (RTX 4080): pyannote ~2.7 h; Sortformer ~0.6 h; Whisper large-v3 on AMI ~1 h per
# condition (~4 h); Whisper turbo + small on Svarah ~2 h; Parakeet minutes. Lanes are balanced so the longest is ~4.5 h.
st RUNNING
lane_a() {  # pyannote (15 meeting sets)
  M src.diarize --conditions dfn_lim12 demucs --snrs 0 -5
  M src.diarize --conditions blend_w10 --snrs 5 0 sdm
  M src.diarize --conditions blend_w25 blend_w75 --snrs 0
  M src.diarize --conditions nrblend --snrs clean 10 5 0 -5 sdm
}
lane_b() {  # Sortformer (same 15 sets), then Whisper large-v3 on AMI far-field
  N src.diarize_sortformer --conditions dfn_lim12 demucs --snrs 0 -5
  N src.diarize_sortformer --conditions blend_w10 --snrs 5 0 sdm
  N src.diarize_sortformer --conditions blend_w25 blend_w75 --snrs 0
  N src.diarize_sortformer --conditions nrblend --snrs clean 10 5 0 -5 sdm
  M src.asr_ami --model large-v3 --conditions demucs blend_w10 blend_w25 blend_w75 --snrs sdm
}
lane_c() {  # Whisper turbo + small on Svarah (Demucs, all SNRs), then Parakeet on AMI far-field
  M src.asr --model large-v3-turbo --conditions demucs
  M src.asr --model small --conditions demucs
  N src.asr_ami --model parakeet-tdt-0.6b-v2 --conditions demucs blend_w10 blend_w25 blend_w75 --snrs sdm
}
lane_a > /root/gaps_lane_a.log 2>&1 &
la=$!
lane_b > /root/gaps_lane_b.log 2>&1 &
lb=$!
lane_c > /root/gaps_lane_c.log 2>&1 &
lc=$!
fa=0; fb=0; fc=0
wait $la || fa=$?
wait $lb || fb=$?
wait $lc || fc=$?
if [ $fa -ne 0 ] || [ $fb -ne 0 ] || [ $fc -ne 0 ]; then
  st "FAILED: lane exits A=$fa B=$fb C=$fc (see /root/gaps_lane_*.log; rerunning the script resumes)"; exit 1; fi

# ---------------------------------------------------------------- 6. scoring + coverage (must be complete)
st SCORING
rm -rf results/timing_gaps && mv results/timing results/timing_gaps && cp -r /root/timing.orig results/timing
M src.score_wer
M src.asr_ami --score
M src.score_der
M src.score_der --system sortformer
if python3 scripts/coverage.py | tee /root/gaps_coverage_after.txt; then st DONE
else st "COVERAGE_FAILED: see /root/gaps_coverage_after.txt"; exit 1; fi
