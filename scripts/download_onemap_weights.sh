#!/usr/bin/env bash
# Download the SED-extracted CLIP weights the OneMap backend needs (~1.3 GB).
# Source: OneMap README (KTH-RPL/OneMap). Target path matches config.toml
# [onemap].clip_checkpoint_path.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-${HERE}/models/onemap/clip.pth}"

if [[ -s "${DEST}" ]]; then
  echo "already present: ${DEST}"
  exit 0
fi

mkdir -p "$(dirname "${DEST}")"
exec "${HERE}/.venv/bin/gdown" 1D_RE4lvA-CiwrP75wsL8Iu1a6NrtrP9T -O "${DEST}"
