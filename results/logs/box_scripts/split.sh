#!/bin/bash
echo SPLIT=RUNNING > /root/split_status
bash /root/memoir/scripts/run_split.sh >> /root/split.log 2>&1 && echo SPLIT=DONE > /root/split_status || echo SPLIT=FAILED > /root/split_status
