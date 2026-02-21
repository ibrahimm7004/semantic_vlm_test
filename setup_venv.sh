#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv --system-site-packages
source .venv/bin/activate

python -m pip install -U pip wheel

if grep -Eiq '^[[:space:]]*(torch|torchvision|torchaudio)([<>=!~].*)?$' requirements-core.txt; then
  echo "ERROR: requirements-core.txt must not contain torch/torchvision/torchaudio." >&2
  exit 1
fi

python -m pip install -r requirements-core.txt

if [[ -f requirements-dev.txt ]]; then
  python -m pip install -r requirements-dev.txt
fi

if [[ "${INSTALL_TORCH:-0}" == "1" ]]; then
  if [[ ! -f requirements-torch.txt ]]; then
    echo "ERROR: INSTALL_TORCH=1 requested but requirements-torch.txt not found." >&2
    exit 1
  fi
  python -m pip install -r requirements-torch.txt
else
  echo "Skipping torch/torchvision install (default)."
  echo "Set INSTALL_TORCH=1 only if you intentionally want pip-managed torch packages."
fi
