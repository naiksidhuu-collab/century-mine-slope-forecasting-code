#!/usr/bin/env bash
# Download the Century Mine archive (de Wit 2025, Zenodo record 15003054, CC BY 4.0) and verify its checksum.
set -euo pipefail
mkdir -p data && cd data
curl -fL -o Data.zip https://zenodo.org/api/records/15003054/files/Data.zip/content
echo "3adeb6c853d2e87249b7d3549a2a00ca  Data.zip" | md5sum -c -
unzip -oq Data.zip
echo "Data ready in data/"
