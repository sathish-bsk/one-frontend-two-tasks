#!/bin/bash
# Second AMI Whisper process (from the END of the queue: headset raw, then far-field dfn_lim12), started once
# the sweep's pyannote job has freed its GPU memory. amiasr.sh skips segments already done when it gets there.
cd /root/memoir
export REQUIRE_GPU=1 LD_LIBRARY_PATH=$(ls -d /root/memoir/.venv-main/lib/python3.11/site-packages/nvidia/*/lib | tr "\n" ":")
P=".venv-main/bin/python -m src.asr_ami --model large-v3"
echo AMIASR2=WAITING > /root/amiasr2_status
while pgrep -f "src[.]diarize" >/dev/null; do sleep 30; done
echo AMIASR2=RUNNING > /root/amiasr2_status
{ $P --conditions raw --snrs clean && $P --conditions dfn_lim12 --snrs sdm; } >> /root/amiasr2.log 2>&1 \
  && echo AMIASR2=DONE > /root/amiasr2_status || echo AMIASR2=FAILED > /root/amiasr2_status
