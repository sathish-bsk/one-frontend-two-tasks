#!/bin/bash
echo PARAKEET=RUNNING > /root/parakeet_status
bash /root/memoir/scripts/run_parakeet.sh >> /root/parakeet.log 2>&1 && echo PARAKEET=DONE > /root/parakeet_status || echo PARAKEET=FAILED > /root/parakeet_status
