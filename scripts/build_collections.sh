#!/usr/bin/env bash
# Build one Qdrant collection per chunking config used in eval/experiments.yaml.
set -euo pipefail
for cfg in "512 0.10" "256 0.10" "1024 0.10" "512 0.0" "512 0.20"; do
  set -- $cfg
  echo "== chunk_size=$1 overlap=$2"
  docker compose --profile tools run --rm ingestion-cli --chunk-size "$1" --overlap "$2"
done
