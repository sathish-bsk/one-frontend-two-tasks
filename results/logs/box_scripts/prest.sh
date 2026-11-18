#!/bin/bash
echo PREST=RUNNING > /root/prest_status
bash /root/memoir/scripts/run_parakeet_rest.sh >> /root/prest.log 2>&1 && echo PREST=DONE > /root/prest_status || echo PREST=FAILED > /root/prest_status
