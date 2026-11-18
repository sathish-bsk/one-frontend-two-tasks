#!/bin/bash
echo SFSWEEP=RUNNING > /root/sfsweep_status
bash /root/memoir/scripts/run_sortformer_sweep.sh >> /root/sfsweep.log 2>&1 && echo SFSWEEP=DONE > /root/sfsweep_status || echo SFSWEEP=FAILED > /root/sfsweep_status
