#!/usr/bin/env bash
# Waits for setup and the HF token, then runs the GPU check and, only if it passes, the full grid.
cd /root/memoir
export PATH="$HOME/.local/bin:$PATH"
until grep -q "^EXIT=" /root/setup.log; do sleep 10; done
grep -q "^EXIT=0" /root/setup.log || { echo "STATUS=SETUP_FAILED" > /root/status; exit 1; }
until [ -s /root/.cache/huggingface/token ]; do echo "STATUS=WAITING_FOR_TOKEN" > /root/status; sleep 10; done
echo "STATUS=GPU_CHECK" > /root/status
make MODE=native gpu-check > /root/gpu_check.log 2>&1 || { echo "STATUS=GPU_CHECK_FAILED" > /root/status; exit 1; }
echo "STATUS=FULL_RUNNING" > /root/status
make MODE=native full > /root/full.log 2>&1 && echo "STATUS=FULL_DONE" > /root/status || echo "STATUS=FULL_FAILED" > /root/status
