#!/bin/bash
# Resume of scripts/run_parakeet_rest.sh from step 4 (AMI) after the out-of-memory stop.
cd /root/memoir
NV_MAIN=$(ls -d $PWD/.venv-main/lib/python3.11/site-packages/nvidia/*/lib | tr "\n" ":")
NV_NEMO=$(ls -d $PWD/.venv-nemo/lib/python3.11/site-packages/nvidia/*/lib | tr "\n" ":")
export REQUIRE_GPU=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo PREST=RUNNING > /root/prest_status
echo "=== resume AMI $(date -u)" >> /root/prest.log
{ LD_LIBRARY_PATH=$NV_NEMO .venv-nemo/bin/python -m src.asr_ami --model parakeet-tdt-0.6b-v2 --conditions raw dfn blend dfn_lim12 --snrs sdm &&
  LD_LIBRARY_PATH=$NV_NEMO .venv-nemo/bin/python -m src.asr_ami --model parakeet-tdt-0.6b-v2 --conditions raw --snrs clean &&
  LD_LIBRARY_PATH=$NV_MAIN .venv-main/bin/python -m src.score_wer &&
  LD_LIBRARY_PATH=$NV_MAIN .venv-main/bin/python -m src.asr_ami --score &&
  LD_LIBRARY_PATH=$NV_MAIN .venv-main/bin/python -m src.plots; } >> /root/prest.log 2>&1 && echo PREST=DONE > /root/prest_status || echo PREST=FAILED > /root/prest_status
