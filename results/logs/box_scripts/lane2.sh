#!/usr/bin/env bash
# Starts when the main run reaches Whisper large-v3 (all enhanced audio exists by then).
# Runs turbo and pyannote on the enhanced conditions alongside it; make full later skips finished work.
cd /root/memoir
until grep -aq "src.asr --model large-v3$" /root/full.log; do sleep 20; grep -q FAILED /root/status && exit 1; done
export REQUIRE_GPU=1 HF_TOKEN=$(cat /root/.cache/huggingface/token)
NV=$(ls -d /root/memoir/.venv-main/lib/python3.11/site-packages/nvidia/*/lib | tr "\n" ":")
export LD_LIBRARY_PATH="$NV${LD_LIBRARY_PATH:-}"
echo "LANE2=RUNNING" > /root/lane2_status
.venv-main/bin/python -m src.asr --model large-v3-turbo --conditions dfn re blend dfn_lim12 > /root/lane2.log 2>&1 \
  && echo "LANE2=DONE" > /root/lane2_status || echo "LANE2=FAILED" > /root/lane2_status
