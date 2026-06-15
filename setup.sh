#!/usr/bin/env bash
# SA3 Drone Bender — download model weights, then configure + build the plugin.
#
# Usage:
#   ./setup.sh [extra cmake args...]
#
# Env vars:
#   SA3_MODELS_DIR   Where to put the weights (default:
#                     ~/Library/Application Support/SA3 Variations/models,
#                     which the plugin finds automatically with no env var
#                     needed at runtime).
#   SKIP_DOWNLOAD=1  Skip the model-weight download step.
#   SKIP_BUILD=1     Skip the cmake configure/build step.
#
# Any extra arguments are passed through to `cmake -S . -B build`, e.g.:
#   ./setup.sh -DMLX_VENV_CMAKE=/path/to/.venv/lib/python3.X/site-packages/mlx/share/cmake/MLX
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${SA3_MODELS_DIR:-$HOME/Library/Application Support/SA3 Variations/models}"

# Base SA3 weights (MLX/safetensors port of Stability AI's medium bundle).
BASE_REPO="maxgraf/sa3-variations-models"
BASE_FILES=(dit_medium_f16.safetensors same_l_encoder_f32.safetensors same_l_decoder_f32.safetensors t5gemma_f16.safetensors)

# Contrastive bending direction vectors (this plugin's own derived artifact).
BEND_REPO="Danhearn/sa3-drone-bender"
BEND_FILE="bending_directions_medium.safetensors"

fetch() {
    local repo="$1" file="$2"
    if [ -f "$MODELS_DIR/$file" ]; then
        echo "  [skip] $file (already present)"
        return
    fi
    echo "  [get]  $file  <-  $repo"
    if command -v hf >/dev/null 2>&1; then
        hf download "$repo" "$file" --local-dir "$MODELS_DIR" --quiet
    else
        curl -L --fail --create-dirs -o "$MODELS_DIR/$file" \
            "https://huggingface.co/$repo/resolve/main/$file"
    fi
}

if [ "${SKIP_DOWNLOAD:-0}" != "1" ]; then
    echo "== Model weights -> $MODELS_DIR =="
    mkdir -p "$MODELS_DIR"
    for f in "${BASE_FILES[@]}"; do
        fetch "$BASE_REPO" "$f"
    done
    fetch "$BEND_REPO" "$BEND_FILE"
fi

if [ "${SKIP_BUILD:-0}" != "1" ]; then
    echo "== Configuring + building =="
    cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release "$@"
    cmake --build "$ROOT/build" -j
fi

echo "Done. Models in: $MODELS_DIR"
