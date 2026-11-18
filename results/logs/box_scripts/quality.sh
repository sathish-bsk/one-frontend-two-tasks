#!/bin/bash
# CPU metrics (10 workers) and GPU DNSMOS side by side, per corpus; then the blend-sweep conditions.
cd /root/memoir
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH=$(ls -d /root/memoir/.venv-main/lib/python3.11/site-packages/nvidia/*/lib | tr "\n" ":")
Q=".venv-quality/bin/python -m"
one() {  # corpus, tag, conditions...
  c=$1; t=$2; shift 2; cond=""; [ $# -gt 0 ] && cond="--conditions $*"
  $Q src.dnsmos --corpus $c --tag "$t" $cond & d=$!
  $Q src.quality --corpus $c --tag "$t" --skip-dnsmos --workers 10 $cond; q=$?
  wait $d; dd=$?
  [ $q -eq 0 ] && [ $dd -eq 0 ] && $Q src.quality --corpus $c --tag "$t" --summarise-only
}
echo QUALITY=RUNNING > /root/quality_status
{ one svarah "" && one ami "" &&
  until grep -q "blend_w75 (raw weight 0.75): wrote" /root/sweep.log 2>/dev/null && grep -c "wrote" /root/sweep.log | grep -q 5; do sleep 30; done &&
  one svarah _sweep blend_w10 blend_w25 blend_w75 && one ami _sweep blend_w25 blend_w75; } >> /root/quality.log 2>&1   && echo QUALITY=DONE > /root/quality_status || echo QUALITY=FAILED > /root/quality_status
