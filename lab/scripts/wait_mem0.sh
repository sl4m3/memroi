#!/usr/bin/env bash
# Wait up to 60 s for the Mem0 REST API OpenAPI document.
set -euo pipefail

BASE="${MEMROI_MEM0_BASE_URL:-http://127.0.0.1:8888}"
for attempt in $(seq 1 60); do
  if curl -fsS "${BASE}/openapi.json" >/dev/null 2>&1; then
    echo "mem0 ready at ${BASE}"
    exit 0
  fi
  sleep 1
done

echo "mem0 did not become ready within 60 s" >&2
exit 1
