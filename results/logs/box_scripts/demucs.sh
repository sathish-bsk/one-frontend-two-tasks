#!/bin/bash
echo DEMUCS=RUNNING > /root/demucs_status
bash /root/memoir/scripts/run_demucs.sh >> /root/demucs.log 2>&1 && echo DEMUCS=DONE > /root/demucs_status || echo DEMUCS=FAILED > /root/demucs_status
