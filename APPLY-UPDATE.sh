#!/bin/bash
set -eu
cd "$(dirname "$0")"
rm -f web/src/components/ResearchReplay.tsx
# Rebuild API and simulator from the same updated backend image.
docker compose build api web simcluster
docker compose up -d --no-deps api web simcluster
