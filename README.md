# SA3 Drone Bender

A real-time JUCE plugin (AU / VST3 / Standalone, macOS) built around a C++ port
of Stable Audio 3's streaming DiT + SAME-S codec (MLX). Two engine modes:

- **Morph** — drop a loop and continuously morph it toward a text prompt
  ("Style"), riding Amount/Intensity/CFG live.
- **Loop** — a self-generating drift/feedback loop (no source needed): each
  render becomes the next render's seed, continuously evolving.

In both modes, the **Bend** XY pad steers the sound along 5 contrastive
direction vectors (Harmonic Brightness, Melodic Activity, Textural Density,
Rhythmic Intensity, Register) bilinearly interpolated across four A/B/C/D
corner presets. Bending applies to the Quality (medium DiT) model, layers 4-11.

## Layout

- `setup.sh` — downloads model weights and builds the plugin in one step (see
  "Build" below).
- `Source/` — JUCE plugin (`PluginProcessor`, `PluginEditor` + WebView bridge,
  `MorphEngine` wrapping the streaming engine).
- `Resources/` — WebView UI (`index.html`, `app.js`, `styles.css`), baked into
  the binary as `BinaryData`.
- `cpp/` — the streaming engine: `stream_runtime` (`AudioRing` +
  `StreamGenerator`) on top of `sa3_orchestrator` (T5Gemma conditioner + DiT +
  SAME-S/SAME-L codecs), built with [MLX](https://github.com/ml-explore/mlx).
- `cmake/vendor_bundle.sh` — post-build step that vendors MLX/SentencePiece
  dylibs (and optionally model weights) into each plugin bundle and re-signs it.
- `assets/bending_directions_medium.safetensors` — the 5 contrastive bending
  direction vectors for the medium DiT (see "Model weights" below).

## Build

Requires macOS, Xcode command line tools (C++20), a Python venv with
`pip install mlx`, and `brew install sentencepiece`.

### One-step setup

```sh
./setup.sh
```

Downloads the model weights (see "Model weights" below) into
`~/Library/Application Support/SA3 Variations/models`, then runs the cmake
configure + build below. Extra arguments are passed through to cmake, e.g.:

```sh
./setup.sh -DMLX_VENV_CMAKE=/path/to/.venv/lib/python3.X/site-packages/mlx/share/cmake/MLX
```

Set `SKIP_DOWNLOAD=1` or `SKIP_BUILD=1` to run only one half, or
`SA3_MODELS_DIR=/custom/path` to install the weights elsewhere.

### Manual

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

`COPY_PLUGIN_AFTER_BUILD` copies the AU/VST3 into
`~/Library/Audio/Plug-Ins/{Components,VST3}` automatically.

If your MLX venv lives somewhere other than this machine's default, override:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DMLX_VENV_CMAKE=/path/to/.venv/lib/python3.X/site-packages/mlx/share/cmake/MLX
```

### Dev iteration (UI only)

Set `SA3_MORPH_RESOURCES=$(pwd)/Resources` to serve the WebView UI straight
from disk without rebuilding the plugin.

## Model weights

This repo does **not** include the SA3 DiT / SAME-S codec weights
(multi-GB `.safetensors`). `./setup.sh` downloads them automatically; to fetch
them manually instead:

- **Base weights** (medium DiT, SAME-L codec, T5Gemma) — an MLX/safetensors
  port of Stability AI's `stabilityai/stable-audio-3-optimized` medium bundle,
  hosted at
  [maxgraf/sa3-variations-models](https://huggingface.co/maxgraf/sa3-variations-models):
  `dit_medium_f16.safetensors`, `same_l_encoder_f32.safetensors`,
  `same_l_decoder_f32.safetensors`, `t5gemma_f16.safetensors`.
- **Bending directions** — `bending_directions_medium.safetensors` (also
  included in this repo at `assets/`), hosted at
  [Danhearn/sa3-drone-bender](https://huggingface.co/Danhearn/sa3-drone-bender).

All five files must live together in one models directory — the orchestrator
loads `bending_directions_medium.safetensors` as a sibling of
`dit_medium*.safetensors`.

At runtime the plugin looks for that directory, in order:

1. `SA3_MODELS_DIR` environment variable
2. `<bundle>/Contents/Resources/models` (if built with `-DSA3_VENDOR_MODELS=ON`)
3. `~/Library/Application Support/SA3 Realtime/models`
4. `~/Library/Application Support/SA3 Variations/models`

`setup.sh` installs into (4) by default.
