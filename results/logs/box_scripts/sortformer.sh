#!/bin/bash
# Sortformer on every AMI condition x level, then DER. Shares the GPU with Whisper/pyannote jobs:
# starts after Demucs enhancement, and retries (resuming per meeting) if memory is briefly short.
cd /root/memoir
export HF_TOKEN=$(cat ~/.cache/huggingface/token 2>/dev/null) REQUIRE_GPU=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=".venv-nemo/bin/python -m src.diarize_sortformer"
echo SORTFORMER=WAITING > /root/sortformer_status
until [ "$(ls data/audio/ami/*/demucs/*.wav 2>/dev/null | wc -l)" -ge 64 ] && ! pgrep -f "src[.]enhance_demucs" >/dev/null; do
  grep -q FAILED /root/demucs_status && { echo SORTFORMER=FAILED > /root/sortformer_status; exit 1; }; sleep 30; done
echo SORTFORMER=RUNNING > /root/sortformer_status
ok=0
for attempt in $(seq 1 15); do
  echo "=== attempt $attempt $(date -u)" >> /root/sortformer.log
  if $S --conditions raw dfn blend dfn_lim12 demucs 2>&1 | grep -v "Streaming Steps\|Diarizing:" >> /root/sortformer.log && [ "${PIPESTATUS[0]}" = 0 ]; then ok=1; break; fi
  sleep 90
done
[ $ok = 1 ] && .venv-main/bin/python -m src.score_der --system sortformer >> /root/sortformer.log 2>&1 \
  && echo SORTFORMER=DONE > /root/sortformer_status || echo SORTFORMER=FAILED > /root/sortformer_status
