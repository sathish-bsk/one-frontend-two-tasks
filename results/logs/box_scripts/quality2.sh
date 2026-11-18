#!/bin/bash
# Finish the quality step: DNSMOS for AMI, then the blend-sweep conditions (CPU metrics + DNSMOS).
cd /root/memoir
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH=$(ls -d /root/memoir/.venv-main/lib/python3.11/site-packages/nvidia/*/lib | tr "\n" ":")
Q=".venv-quality/bin/python -m"
echo QUALITY=RUNNING > /root/quality_status
{ $Q src.dnsmos --corpus ami && $Q src.quality --corpus ami --summarise-only &&
  $Q src.dnsmos --corpus svarah --tag _sweep --conditions blend_w10 blend_w25 blend_w75 &&
  $Q src.quality --corpus svarah --tag _sweep --skip-dnsmos --workers 10 --conditions blend_w10 blend_w25 blend_w75 &&
  $Q src.dnsmos --corpus ami --tag _sweep --conditions blend_w25 blend_w75 &&
  $Q src.quality --corpus ami --tag _sweep --skip-dnsmos --workers 10 --conditions blend_w25 blend_w75; } >> /root/quality.log 2>&1   && echo QUALITY=DONE > /root/quality_status || echo QUALITY=FAILED > /root/quality_status
