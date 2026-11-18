#!/usr/bin/env bash
# Fetch MUSAN (OpenSLR 17, ~11 GB) and keep only musan/noise (~1 GB) in data/raw/musan/noise.
# Run on the GPU machine. Each OpenSLR mirror gives only ~5 MB/s per connection, so the archive is
# downloaded in parallel pieces from several mirrors with aria2c, extracted, then deleted.
set -euo pipefail
# Skip if already fetched (MUSAN noise has 930 files), so `make full` can be re-run after an interruption.
if [ "$(find data/raw/musan/noise -name '*.wav' 2>/dev/null | wc -l)" -ge 930 ]; then
  echo "MUSAN noise already present"; exit 0
fi
mkdir -p data/raw
P=resources/17/musan.tar.gz
MIRRORS="https://openslr.trmal.net https://www.openslr.org https://openslr.elda.org"
command -v aria2c >/dev/null || apt-get install -y -qq aria2 >/dev/null 2>&1 || true

rm -rf data/raw/musan/noise
if command -v aria2c >/dev/null; then
  urls=""; for m in $MIRRORS; do urls="$urls $m/$P"; done
  # -c resumes a partial download after an interruption
  aria2c -c -x 16 -s 16 -k 20M --file-allocation=none --console-log-level=warn --summary-interval=60 \
    -d data/raw -o musan.tar.gz $urls
  echo "musan.tar.gz md5: $(md5sum data/raw/musan.tar.gz | awk '{print $1}')"
  tar -xzf data/raw/musan.tar.gz -C data/raw --wildcards 'musan/noise/*'
  rm -f data/raw/musan.tar.gz
else
  # fallback: stream from one mirror (slow, ~45 min)
  curl -L --fail --retry 3 -sS "https://www.openslr.org/$P" | tar -xz -C data/raw --wildcards 'musan/noise/*'
fi
n=$(find data/raw/musan/noise -name '*.wav' 2>/dev/null | wc -l)
echo "noise files: $n"
[ "$n" -ge 930 ] || { echo "MUSAN noise incomplete ($n files)" >&2; exit 1; }
find data/raw/musan/noise -maxdepth 1 -type d
