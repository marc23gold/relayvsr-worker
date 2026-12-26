#!/usr/bin/env bash
set -euo pipefail
case "${MODE_TO_RUN:-pod}" in
  pod) exec python3 -u /pod_batch.py ;;
  cpu) exec python3 -u /finalize_batch.py ;;
  *) exec python3 -u /handler.py ;;
esac
