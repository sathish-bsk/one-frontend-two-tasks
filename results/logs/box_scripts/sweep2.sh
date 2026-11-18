#!/bin/bash
# Reduced blend sweep (GPU time): large-v3 at 0 and 5 dB only; diarization 25/75 % at 5 dB and far-field.
cd /root/memoir
export REQUIRE_GPU=1 LD_LIBRARY_PATH=$(ls -d /root/memoir/.venv-main/lib/python3.11/site-packages/nvidia/*/lib | tr "\n" ":")
export HF_TOKEN=$(cat ~/.cache/huggingface/token 2>/dev/null)
M=".venv-main/bin/python -m"
echo SWEEP=RUNNING > /root/sweep_status
echo "=== sweep2 $(date -u)" >> /root/sweep.log
{ $M src.asr --model large-v3 --conditions blend_w10 blend_w25 blend_w75 --snrs 0 5 & a=$!
  $M src.diarize --conditions blend_w25 blend_w75 --snrs 5 sdm & d=$!
  wait $a && wait $d &&
  rm -rf results/timing_sweep && mv results/timing results/timing_sweep && mv results/timing.main results/timing &&
  $M src.score_wer && $M src.score_der && $M src.plots; } >> /root/sweep.log 2>&1 \
  && echo SWEEP=DONE > /root/sweep_status || echo SWEEP=FAILED > /root/sweep_status
