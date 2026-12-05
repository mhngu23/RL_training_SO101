#!/usr/bin/env bash
# Create the training venv and fetch the SO-101 MuJoCo model.
#
# The venv lives on /scratch by default because $HOME has very little quota.
# Override with SO101_VENV=/some/path.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${SO101_VENV:-/scratch/$USER/venvs/so101_verl}"

command -v uv >/dev/null || { echo "uv not found: https://docs.astral.sh/uv/" >&2; exit 1; }

if [[ ! -x "$VENV/bin/python" ]]; then
  uv venv --python 3.12 "$VENV"
fi

# Cache and venv may be on different filesystems; copy instead of hardlinking.
export UV_LINK_MODE=copy
VIRTUAL_ENV="$VENV" uv pip install -e "$REPO_DIR[train,video,dev]"

# Prebuilt flash-attn matching torch 2.9 / CUDA 12 / py3.12 (building from source takes ~1h).
FA_WHL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
VIRTUAL_ENV="$VENV" uv pip install "flash-attn @ $FA_WHL"
# The wheel bundles flash_attn.cute (FA4, Blackwell-only). vLLM probes it at import time and it
# crashes with an AttributeError against the installed cutlass-dsl; vLLM only tolerates
# ImportError. H100 never uses FA4, so remove it.
rm -rf "$("$VENV/bin/python" -c 'import flash_attn, os; print(os.path.dirname(flash_attn.__file__))')/cute"

bash "$REPO_DIR/scripts/fetch_assets.sh"

echo
echo "Done. Activate with:  source $VENV/bin/activate"
