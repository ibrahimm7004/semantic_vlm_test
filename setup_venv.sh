#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv --system-site-packages
source .venv/bin/activate

python -m pip install -U pip wheel

if grep -Eiq '^(torch|torchvision|torchaudio)([<>=!~].*)?$' requirements.txt; then
  grep -Eiv '^(torch|torchvision|torchaudio)([<>=!~].*)?$' requirements.txt > requirements-core.txt
  python -m pip install -r requirements-core.txt
else
  python -m pip install -r requirements.txt
fi
