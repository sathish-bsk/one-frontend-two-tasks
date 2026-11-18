#!/bin/bash
echo SWEEP=RUNNING > /root/sweep_status
echo "=== restart $(date -u)" >> /root/sweep.log
bash /root/memoir/scripts/sweep_blend.sh >> /root/sweep.log 2>&1 && echo SWEEP=DONE > /root/sweep_status || echo SWEEP=FAILED > /root/sweep_status
