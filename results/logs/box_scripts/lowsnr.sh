#!/bin/bash
echo LOWSNR=RUNNING > /root/lowsnr_status
bash /root/memoir/scripts/run_lowsnr.sh 2>&1 | grep --line-buffered -v "Streaming Steps\|Diarizing:" >> /root/lowsnr.log
[ "${PIPESTATUS[0]}" = 0 ] && echo LOWSNR=DONE > /root/lowsnr_status || echo LOWSNR=FAILED > /root/lowsnr_status
