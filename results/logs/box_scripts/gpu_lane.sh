#!/usr/bin/env bash
# GPU work that needs only raw audio, run alongside the CPU-bound DFN step. make full skips it later.
cd /root/memoir
export REQUIRE_GPU=1
export HF_TOKEN=$(cat /root/.cache/huggingface/token)
NV=$(ls -d /root/memoir/.venv-main/lib/python3.11/site-packages/nvidia/*/lib | tr "\n" ":")
export LD_LIBRARY_PATH="$NV${LD_LIBRARY_PATH:-}"
PY=.venv-main/bin/python
echo "LANE=RUNNING" > /root/lane_status
ok=1
for m in large-v3 large-v3-turbo small; do $PY -m src.asr --model $m --conditions raw || ok=0; done
$PY -m src.diarize --conditions raw || ok=0
[ $ok = 1 ] && echo "LANE=DONE" > /root/lane_status || echo "LANE=FAILED" > /root/lane_status
