#!/usr/bin/env bash
# (Re)starts the full grid; finished files are skipped.
cd /root/memoir
export PATH="$HOME/.local/bin:$PATH"
echo "STATUS=FULL_RUNNING" > /root/status
echo "=== restart $(date -u)" >> /root/full.log
make MODE=native full >> /root/full.log 2>&1 && echo "STATUS=FULL_DONE" > /root/status || echo "STATUS=FULL_FAILED" > /root/status
