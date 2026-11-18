#!/usr/bin/env bash
# Run DeepFilterNet in N parallel shards (default 3) for one corpus and condition.
#   DFN='.venv-dfn/bin/python -m' bash scripts/dfn_parallel.sh svarah [--atten-lim 12]
# Each file is pre/post-processed on one CPU core, so a few processes side by side keep the GPU busier.
# Shares are fixed by file name (see enhance_dfn --shard), so shards never overlap.
set -uo pipefail
: "${DFN:?run via make}"
corpus=$1; shift
n=${DFN_SHARDS:-3}
pids=()
for k in $(seq 0 $((n - 1))); do
  eval "$DFN src.enhance_dfn --corpus $corpus --shard $k/$n $*" &
  pids+=($!)
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
exit $fail
