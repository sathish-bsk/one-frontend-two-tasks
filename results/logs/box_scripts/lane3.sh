#!/usr/bin/env bash
cd /root/memoir
until grep -aq "src.asr --model large-v3$" /root/full.log; do sleep 20; grep -q FAILED /root/status && exit 1; done
export REQUIRE_GPU=1 HF_TOKEN=$(cat /root/.cache/huggingface/token)
echo "LANE3=RUNNING" > /root/lane3_status
.venv-main/bin/python -m src.diarize --conditions dfn blend dfn_lim12 > /root/lane3.log 2>&1 \
  && echo "LANE3=DONE" > /root/lane3_status || echo "LANE3=FAILED" > /root/lane3_status
