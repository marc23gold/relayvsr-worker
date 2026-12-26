#!/usr/bin/env bash
set -euo pipefail
if [ "${MODE_TO_RUN:-pod}" = "pod" ]; then
  exec python3 -u /pod_batch.py
else
  exec python3 -u /handler.py
fi
