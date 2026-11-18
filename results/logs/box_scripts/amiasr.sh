#!/bin/bash
# Whisper large-v3 on AMI segments, one process (GPU memory): starts once DNSMOS-Svarah has freed its memory.
cd /root/memoir
export REQUIRE_GPU=1 LD_LIBRARY_PATH=$(ls -d /root/memoir/.venv-main/lib/python3.11/site-packages/nvidia/*/lib | tr "\n" ":")
P=".venv-main/bin/python -m src.asr_ami --model large-v3"
echo AMIASR=WAITING > /root/amiasr_status
until [ -f results/quality/dnsmos_svarah_items.csv ] || grep -q FAILED /root/quality_status; do sleep 30; done
echo AMIASR=RUNNING > /root/amiasr_status
{ $P --conditions raw dfn blend --snrs sdm && $P --conditions raw --snrs clean &&
  $P --conditions dfn_lim12 --snrs sdm && .venv-main/bin/python -m src.asr_ami --score; } >> /root/amiasr.log 2>&1   && echo AMIASR=DONE > /root/amiasr_status || echo AMIASR=FAILED > /root/amiasr_status
